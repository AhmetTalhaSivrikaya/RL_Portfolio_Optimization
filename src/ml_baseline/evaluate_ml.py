"""
Denetimli Makine Öğrenmesi (ML) Backtest ve Tahmin Metrikleri Değerlendirme Betiği

Kullanım (proje kök dizininden):
    python src/ml_baseline/evaluate_ml.py
    python src/ml_baseline/evaluate_ml.py --models ridge gbr --split test
    python src/ml_baseline/evaluate_ml.py --models ridge gbr --split val
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_AGENT_DIR = REPO_ROOT / "src" / "rl_agent"
for p in (str(REPO_ROOT), str(RL_AGENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.ml_baseline.train_ml import build_supervised_dataset, simulate_ml_policy  # noqa: E402
from src.rl_agent.market_data_validator import (  # noqa: E402
    INITIAL_BALANCE,
    load_and_validate_data,
    validate_results_file,
)
from src.rl_agent.train import buy_and_hold_reference  # noqa: E402


def _calc_reg_and_cls_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.0,
) -> dict[str, float]:
    """Tek bir seri veya birleştirilmiş dizi için regresyon ve yönlü sınıflandırma metriklerini hesaplar."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    y_true_dir = (y_true > threshold).astype(int)
    y_pred_dir = (y_pred > threshold).astype(int)

    f1 = float(f1_score(y_true_dir, y_pred_dir, zero_division=0))
    precision = float(precision_score(y_true_dir, y_pred_dir, zero_division=0))
    recall = float(recall_score(y_true_dir, y_pred_dir, zero_division=0))
    hit_rate = float(np.mean(y_true_dir == y_pred_dir))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "directional_f1": f1,
        "directional_precision": precision,
        "directional_recall": recall,
        "directional_accuracy": hit_rate,
        "n_samples": int(len(y_true)),
    }


def compute_prediction_metrics(
    models: dict,
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
    horizon: int = 5,
    cash_hurdle: float = 0.0,
) -> dict:
    """
    Eğitilmiş hisse bazlı regresyon modellerinin t -> t+horizon ileri getiri tahminleri için
    genel (overall) ve hisse bazlı (per_asset) MSE, RMSE, MAE, R2 ve Yönlü F1 skorlarını hesaplar.
    """
    X, Y_df = build_supervised_dataset(prices_df, features_df, horizon=horizon)

    per_asset: dict[str, dict[str, float]] = {}
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    for asset in Y_df.columns:
        y_true = Y_df[asset].to_numpy(dtype=np.float64)
        y_pred = np.asarray(models[asset].predict(X), dtype=np.float64)

        all_true.append(y_true)
        all_pred.append(y_pred)
        per_asset[asset] = _calc_reg_and_cls_scores(y_true, y_pred, threshold=cash_hurdle)

    y_true_flat = np.concatenate(all_true)
    y_pred_flat = np.concatenate(all_pred)
    overall = _calc_reg_and_cls_scores(y_true_flat, y_pred_flat, threshold=cash_hurdle)

    return {
        "horizon": int(horizon),
        "direction_threshold": float(cash_hurdle),
        "overall": overall,
        "per_asset": per_asset,
    }


def evaluate_ml_family(
    model_family: str,
    data_dir: str = "data/processed",
    model_dir: str = "models_ml",
    split: str = "test",
    results_dir: str = "data/results",
):
    os.makedirs(results_dir, exist_ok=True)
    bundle_path = os.path.join(model_dir, model_family, "best_model.joblib")
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(
            f"{bundle_path} bulunamadı. Önce çalıştırın: python src/ml_baseline/train_ml.py"
        )

    bundle = joblib.load(bundle_path)
    env_params = bundle["env_params"]
    horizon = int(bundle.get("horizon", 5))
    cash_hurdle = float(bundle.get("cash_hurdle", 0.0))

    prices_df, features_df = load_and_validate_data(
        f"{data_dir}/{split}_prices.csv", f"{data_dir}/{split}_features.csv"
    )
    if list(prices_df.columns) != bundle["asset_names"]:
        raise ValueError("Veri setindeki hisse sırası eğitimdekiyle uyuşmuyor.")

    # 1. Portföy backtest simülasyonu
    metrics, records = simulate_ml_policy(
        models=bundle["models"],
        prices_df=prices_df,
        features_df=features_df,
        env_params=env_params,
        signal_scale=bundle["signal_scale"],
        cash_hurdle=cash_hurdle,
    )

    # 2. Regresyon (MSE, RMSE, MAE, R2) ve Yönlü Sınıflandırma (F1, Precision, Recall) metrikleri
    pred_metrics = compute_prediction_metrics(
        models=bundle["models"],
        prices_df=prices_df,
        features_df=features_df,
        horizon=horizon,
        cash_hurdle=cash_hurdle,
    )

    method = f"ml_{model_family}"
    out_csv = os.path.join(results_dir, f"{method}_backtest_results.csv")
    results_df = pd.DataFrame(records)
    results_df.to_csv(out_csv, index=False)
    validate_results_file(out_csv)

    ref = buy_and_hold_reference(prices_df, env_params["window_size"], env_params["commission_rate"])
    ov = pred_metrics["overall"]

    print(
        f"\n📊 ML Backtest ({method}, {split}) — "
        f"{results_df['Date'].iloc[0]} → {results_df['Date'].iloc[-1]}"
    )
    print(
        f"   {method:<16} : {INITIAL_BALANCE:,.0f} → {metrics['final_value']:,.2f} | "
        f"getiri %{metrics['total_return_pct']:+.2f} | Sharpe {metrics['sharpe']:+.3f} | "
        f"maxDD %{metrics['max_drawdown_pct']:.2f} | ort. turnover {metrics['avg_turnover']:.3f} | "
        f"toplam komisyon {metrics['total_commission']:,.0f}"
    )
    print(
        f"   Eşit ağırlık B&H : getiri %{ref['total_return_pct']:+.2f} | Sharpe {ref['sharpe']:+.3f} | "
        f"maxDD %{ref['max_drawdown_pct']:.2f}"
    )
    print(
        f"   Tahmin (Genel)   : MSE {ov['mse']:.6f} | RMSE {ov['rmse']:.5f} | "
        f"MAE {ov['mae']:.5f} | R² {ov['r2']:+.4f} | Yönlü F1 {ov['directional_f1']:.4f} "
        f"(Acc %{ov['directional_accuracy'] * 100:.1f})"
    )
    for asset, m_a in pred_metrics["per_asset"].items():
        print(
            f"     • {asset:<10} : RMSE {m_a['rmse']:.5f} | MAE {m_a['mae']:.5f} | "
            f"R² {m_a['r2']:+.4f} | F1 {m_a['directional_f1']:.4f}"
        )

    summary = {
        "split": split,
        "method": method,
        "model_family": model_family,
        "hyperparams": bundle["hyperparams"],
        "signal_scale": bundle["signal_scale"],
        "horizon": horizon,
        "first_date": results_df["Date"].iloc[0],
        "last_date": results_df["Date"].iloc[-1],
        "metrics": metrics,
        "prediction_metrics": pred_metrics,
        "buy_and_hold_reference": ref,
        "env_params": env_params,
    }
    summary_path = os.path.join(results_dir, f"{method}_backtest_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"✅ Sonuçlar ve tahmin metrikleri kaydedildi: {out_csv} & {summary_path}")
    return results_df, summary


def main():
    ap = argparse.ArgumentParser(description="Eğitilmiş ML modellerini backtest et ve tahmin metriklerini hesapla")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--model-dir", default="models_ml")
    ap.add_argument("--models", nargs="+", default=["ridge", "gbr"], choices=["ridge", "gbr"])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--results-dir", default="data/results")
    args = ap.parse_args()

    for m in args.models:
        evaluate_ml_family(m, args.data_dir, args.model_dir, args.split, args.results_dir)


if __name__ == "__main__":
    main()
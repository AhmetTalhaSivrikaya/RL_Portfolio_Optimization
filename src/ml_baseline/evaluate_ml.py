"""
Denetimli Makine Öğrenmesi (ML) Backtest / Değerlendirme Betiği

Kullanım (proje kök dizininden):
    python src/ml_baseline/evaluate_ml.py
    python src/ml_baseline/evaluate_ml.py --models ridge gbr --split test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_AGENT_DIR = REPO_ROOT / "src" / "rl_agent"
for p in (str(REPO_ROOT), str(RL_AGENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.ml_baseline.train_ml import simulate_ml_policy  # noqa: E402
from src.rl_agent.market_data_validator import INITIAL_BALANCE, load_and_validate_data, validate_results_file  # noqa: E402
from src.rl_agent.train import buy_and_hold_reference  # noqa: E402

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

    prices_df, features_df = load_and_validate_data(
        f"{data_dir}/{split}_prices.csv", f"{data_dir}/{split}_features.csv"
    )
    if list(prices_df.columns) != bundle["asset_names"]:
        raise ValueError("Test verisindeki hisse sırası eğitimdekiyle uyuşmuyor.")

    metrics, records = simulate_ml_policy(
        models=bundle["models"],
        prices_df=prices_df,
        features_df=features_df,
        env_params=env_params,
        signal_scale=bundle["signal_scale"],
        cash_hurdle=bundle["cash_hurdle"],
    )

    method = f"ml_{model_family}"
    out_csv = os.path.join(results_dir, f"{method}_backtest_results.csv")
    results_df = pd.DataFrame(records)
    results_df.to_csv(out_csv, index=False)
    validate_results_file(out_csv)

    ref = buy_and_hold_reference(prices_df, env_params["window_size"], env_params["commission_rate"])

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

    summary = {
        "split": split,
        "method": method,
        "model_family": model_family,
        "hyperparams": bundle["hyperparams"],
        "signal_scale": bundle["signal_scale"],
        "first_date": results_df["Date"].iloc[0],
        "last_date": results_df["Date"].iloc[-1],
        "metrics": metrics,
        "buy_and_hold_reference": ref,
        "env_params": env_params,
    }
    with open(os.path.join(results_dir, f"{method}_backtest_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"✅ Sonuçlar kaydedildi: {out_csv}")
    return results_df, summary


def main():
    ap = argparse.ArgumentParser(description="Eğitilmiş ML modellerini backtest et")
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
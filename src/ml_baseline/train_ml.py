"""
Denetimli Makine Öğrenmesi (Supervised ML) Portföy Eğitim Betiği

Yöntem (Predict-then-Optimize):
  1. Her hisse senedi için t günündeki teknik indikatörlerden t+5 iş günlük ileri getiri tahmin edilir.
  2. Eğitim setinin son `horizon` satırı (val setiyle sızıntı olmaması için) kesilir.
  3. Tahmin edilen getiriler risk/volatilite ölçeği ve Softmax ile portföy ağırlıklarına (W_* + W_CASH)
     dönüştürülür; model hiperparametreleri yalnızca VALIDATION Sharpe oranına göre seçilir.

Kullanım (proje kök dizininden):
    python src/ml_baseline/train_ml.py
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

REPO_ROOT = Path(__file__).resolve().parents[2]
RL_AGENT_DIR = REPO_ROOT / "src" / "rl_agent"
for p in (str(REPO_ROOT), str(RL_AGENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.rl_agent.env import PortfolioEnv  # noqa: E402
from src.rl_agent.market_data_validator import load_and_validate_data, validate_split_continuity  # noqa: E402
from src.rl_agent.train import buy_and_hold_reference, compute_metrics  # noqa: E402

def build_supervised_dataset(
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
    horizon: int = 5,
) -> tuple[np.ndarray, pd.DataFrame]:
    """t günü özelliklerinden (t -> t+horizon) ileri getiriyi üretir. Son `horizon` satır atılır."""
    fwd_returns = prices_df.shift(-horizon) / prices_df - 1.0
    valid_idx = fwd_returns.dropna().index
    X = features_df.loc[valid_idx].to_numpy(dtype=np.float64)
    Y = fwd_returns.loc[valid_idx]
    return X, Y


def predictions_to_action(
    pred_returns: np.ndarray,
    signal_scale: float,
    action_scale: float,
    cash_hurdle: float = 0.0,
) -> np.ndarray:
    """
    Tahmin edilen hisse getirilerini PortfolioEnv._softmax(action) ile uyumlu logit vektörüne çevirir.
    Tüm hisselerin beklenen getirisi `cash_hurdle` altındaysa ağırlık otomatik olarak W_CASH'e kayar.
    """
    scores = np.append(np.asarray(pred_returns, dtype=np.float64), float(cash_hurdle))
    logits = (scores * float(signal_scale)) / float(action_scale)
    return np.clip(logits, -10.0, 10.0).astype(np.float32)


def simulate_ml_policy(
    models: dict,
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
    env_params: dict,
    signal_scale: float,
    cash_hurdle: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Eğitilmiş regresyon modellerini PortfolioEnv üzerinde deterministik olarak simüle eder."""
    env = PortfolioEnv(prices_df, features_df, **env_params)
    obs, _ = env.reset()
    feat_values = features_df.to_numpy(dtype=np.float64)

    records, rets, pvs, turns = [], [], [], []
    while True:
        # t karar adımında gözlemlenen en güncel özellik satırı (t - 1) indeksidir (sıfır sızıntı)
        x_t = feat_values[env.current_step - 1].reshape(1, -1)
        preds = np.array([float(models[asset].predict(x_t)[0]) for asset in env.asset_names])

        action = predictions_to_action(
            pred_returns=preds,
            signal_scale=signal_scale,
            action_scale=env.action_scale,
            cash_hurdle=cash_hurdle,
        )
        obs, _, terminated, truncated, info = env.step(action)

        row = {
            "Date": info["date"],
            "Portfolio_Value": round(info["portfolio_value"], 2),
            "Daily_Return": round(info["step_return"], 8),
        }
        for name, w in zip(env.asset_names, info["weights"][:-1]):
            row[f"W_{name}"] = round(float(w), 6)
        row["W_CASH"] = round(float(info["weights"][-1]), 6)
        row["Turnover"] = round(info["turnover"], 6)
        row["Commission"] = round(info["commission_cost"], 4)
        records.append(row)

        rets.append(info["step_return"])
        pvs.append(info["portfolio_value"])
        turns.append(info["turnover"])
        if terminated or truncated:
            break

    metrics = compute_metrics(rets, pvs, turns)
    metrics["total_commission"] = float(sum(r["Commission"] for r in records))
    return metrics, records


def fit_asset_models(
    model_family: str,
    X_train: np.ndarray,
    Y_train: pd.DataFrame,
    params: dict,
    seed: int = 42,
) -> dict:
    fitted = {}
    for asset in Y_train.columns:
        y = Y_train[asset].to_numpy(dtype=np.float64)
        if model_family == "ridge":
            reg = Ridge(alpha=params["alpha"], random_state=seed)
        elif model_family == "gbr":
            reg = HistGradientBoostingRegressor(
                max_iter=params["max_iter"],
                max_depth=params["max_depth"],
                learning_rate=params["learning_rate"],
                l2_regularization=params["l2_regularization"],
                min_samples_leaf=20,
                random_state=seed,
            )
        else:
            raise ValueError(f"Bilinmeyen model ailesi: {model_family}")
        reg.fit(X_train, y)
        fitted[asset] = reg
    return fitted


def train_and_select_family(
    model_family: str,
    param_grid: list[dict],
    signal_scales: list[float],
    train_data: tuple[pd.DataFrame, pd.DataFrame],
    val_data: tuple[pd.DataFrame, pd.DataFrame],
    env_params: dict,
    horizon: int,
    model_dir: str,
    seed: int = 42,
) -> dict:
    train_p, train_f = train_data
    val_p, val_f = val_data

    X_train, Y_train = build_supervised_dataset(train_p, train_f, horizon=horizon)
    X_val, Y_val = build_supervised_dataset(val_p, val_f, horizon=horizon)

    best_sharpe = -np.inf
    best_bundle = None
    best_record = None

    print(f"\n=== ML Model Ailesi: {model_family.upper()} (Validation Grid Search) ===")
    for p in param_grid:
        models = fit_asset_models(model_family, X_train, Y_train, p, seed=seed)

        # Validation tahmin hatası (RMSE)
        val_preds = np.column_stack([models[a].predict(X_val) for a in Y_val.columns])
        val_rmse = float(np.sqrt(np.mean((val_preds - Y_val.to_numpy()) ** 2)))

        for scale in signal_scales:
            m, _ = simulate_ml_policy(
                models=models,
                prices_df=val_p,
                features_df=val_f,
                env_params=env_params,
                signal_scale=scale,
                cash_hurdle=0.0,
            )
            if m["sharpe"] > best_sharpe:
                best_sharpe = m["sharpe"]
                best_bundle = {
                    "models": models,
                    "model_family": model_family,
                    "hyperparams": p,
                    "signal_scale": scale,
                    "cash_hurdle": 0.0,
                    "horizon": horizon,
                    "env_params": env_params,
                    "asset_names": list(train_p.columns),
                }
                best_record = {
                    "model_family": model_family,
                    "method_name": f"ml_{model_family}",
                    "hyperparams": p,
                    "signal_scale": scale,
                    "val_rmse": val_rmse,
                    **{f"val_{k}": v for k, v in m.items()},
                }

    out_dir = os.path.join(model_dir, model_family)
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(best_bundle, os.path.join(out_dir, "best_model.joblib"))
    with open(os.path.join(out_dir, "train_config.json"), "w", encoding="utf-8") as fh:
        json.dump(best_record, fh, indent=2, ensure_ascii=False)

    print(
        f"   ⭐ En iyi {model_family.upper()}: params={best_record['hyperparams']}, "
        f"scale={best_record['signal_scale']} | Val Getiri %{best_record['val_total_return_pct']:+.2f} | "
        f"Val Sharpe {best_record['val_sharpe']:+.3f} | MaxDD %{best_record['val_max_drawdown_pct']:.2f}"
    )
    return best_record


def main():
    ap = argparse.ArgumentParser(description="Denetimli ML portföy baseline eğitimi")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--model-dir", default="models_ml")
    ap.add_argument("--horizon", type=int, default=5, help="İleri getiri tahmin ufku (iş günü)")
    ap.add_argument("--window-size", type=int, default=10)
    ap.add_argument("--commission", type=float, default=0.001)
    ap.add_argument("--action-scale", type=float, default=5.0)
    ap.add_argument("--cash-daily-return", type=float, default=0.0)
    ap.add_argument("--turnover-penalty", type=float, default=0.01)
    ap.add_argument("--rebalance-threshold", type=float, default=0.05)
    ap.add_argument("--rebalance-freq", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    d = args.data_dir
    train_data = load_and_validate_data(f"{d}/train_prices.csv", f"{d}/train_features.csv")
    val_data = load_and_validate_data(f"{d}/val_prices.csv", f"{d}/val_features.csv")
    validate_split_continuity({"train": train_data, "val": val_data})

    env_params = {
        "window_size": args.window_size,
        "commission_rate": args.commission,
        "action_scale": args.action_scale,
        "cash_daily_return": args.cash_daily_return,
        "turnover_penalty": args.turnover_penalty,
        "rebalance_threshold": args.rebalance_threshold,
        "rebalance_freq": args.rebalance_freq,
    }

    bh = buy_and_hold_reference(val_data[0], args.window_size, args.commission)
    print(
        f"\n📏 Referans (val, eşit ağırlık al-ve-tut): getiri %{bh['total_return_pct']:+.2f} | "
        f"Sharpe {bh['sharpe']:+.3f} | maxDD %{bh['max_drawdown_pct']:.2f}"
    )

    ridge_grid = [{"alpha": a} for a in [1.0, 10.0, 100.0, 500.0, 1000.0]]
    gbr_grid = [
        {"max_iter": 100, "max_depth": 2, "learning_rate": 0.03, "l2_regularization": 1.0},
        {"max_iter": 150, "max_depth": 3, "learning_rate": 0.03, "l2_regularization": 5.0},
        {"max_iter": 100, "max_depth": 3, "learning_rate": 0.05, "l2_regularization": 10.0},
    ]
    signal_scales = [10.0, 25.0, 50.0, 100.0]

    ridge_res = train_and_select_family(
        "ridge", ridge_grid, signal_scales, train_data, val_data, env_params, args.horizon, args.model_dir, args.seed
    )
    gbr_res = train_and_select_family(
        "gbr", gbr_grid, signal_scales, train_data, val_data, env_params, args.horizon, args.model_dir, args.seed
    )

    summary = {
        "buy_and_hold_val_reference": bh,
        "models": [ridge_res, gbr_res],
        "env_params": env_params,
    }
    with open(os.path.join(args.model_dir, "ml_training_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"\n✅ ML modelleri kaydedildi: {args.model_dir}/")


if __name__ == "__main__":
    main()
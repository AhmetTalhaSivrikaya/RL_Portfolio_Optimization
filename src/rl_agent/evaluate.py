"""
Backtest / Değerlendirme Betiği (v3 — Tekli Seed + Çoklu Seed Ensemble Desteği)

Özellikler:
  * Ortam, eğitimde kaydedilen train_config.json'dan kurulur (eğitim ve değerlendirme ortamı birebir aynı).
  * Tekli seed modu: --seed verilmezse models/training_summary.json'daki en iyi seed (val Sharpe) kullanılır.
  * Ensemble modu (--ensemble): Birden fazla seed'in Softmax hedef ağırlıklarının ortalamasını alarak
    tek bir ortak portföy üzerinde deterministik backtest çalıştırır.
  * Çıktı arayuz_sozlesmesi.md §3 şemasındadır: NET Daily_Return (komisyon dahil), W_* ağırlıkları,
    Turnover ve Commission. Dosya yazıldıktan sonra doğrulayıcıyla otomatik denetlenir.

Kullanım (proje kök dizininden):
    python src/rl_agent/evaluate.py                                  # test seti, en iyi tekil seed
    python src/rl_agent/evaluate.py --ensemble                       # test seti, tüm eğitilmiş seed'lerin ensemble'ı
    python src/rl_agent/evaluate.py --ensemble --ensemble-seeds 42 43 44
    python src/rl_agent/evaluate.py --split val --ensemble           # val seti üzerinde ensemble kontrolü
"""
import argparse
import json
import os
from typing import List, Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import PortfolioEnv
from market_data_validator import INITIAL_BALANCE, load_and_validate_data, validate_results_file
from train import buy_and_hold_reference, compute_metrics


def resolve_seed(model_dir: str, seed: Optional[int]) -> int:
    if seed is not None:
        return int(seed)
    summary_path = os.path.join(model_dir, "training_summary.json")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"{summary_path} bulunamadı. Önce eğitim yapın (python src/rl_agent/train.py) veya --seed verin."
        )
    with open(summary_path, encoding="utf-8") as fh:
        return int(json.load(fh)["best_seed"])


def resolve_ensemble_seeds(model_dir: str, seeds: Optional[List[int]]) -> List[int]:
    if seeds:
        return [int(s) for s in seeds]
    summary_path = os.path.join(model_dir, "training_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as fh:
            data = json.load(fh)
        resolved = [int(item["seed"]) for item in data.get("seeds", [])]
        if resolved:
            return resolved
    # training_summary.json yoksa seed_* klasörlerini tara
    discovered = sorted(
        int(d.split("_", 1)[1])
        for d in os.listdir(model_dir)
        if d.startswith("seed_") and d.split("_", 1)[1].isdigit()
    )
    if not discovered:
        raise FileNotFoundError(f"{model_dir} altında hiç seed_* klasörü bulunamadı.")
    return discovered


def _load_seed_artifacts(
    model_dir: str,
    seed: int,
    checkpoint: str,
    prices_df: pd.DataFrame,
    features_df: pd.DataFrame,
):
    seed_dir = os.path.join(model_dir, f"seed_{seed}")
    cfg_path = os.path.join(seed_dir, "train_config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Konfigürasyon dosyası bulunamadı: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    env_params = cfg["env_params"]

    raw_env = PortfolioEnv(prices_df, features_df, **env_params)
    try:
        vec_env = VecNormalize.load(
            os.path.join(seed_dir, f"{checkpoint}_vecnormalize.pkl"),
            DummyVecEnv([lambda: raw_env]),
        )
        vec_env.training = False
        vec_env.norm_reward = False
        model = PPO.load(os.path.join(seed_dir, f"{checkpoint}_model"), env=vec_env, device="cpu")
    except (ValueError, AssertionError) as exc:
        raise SystemExit(
            f"HATA: Seed {seed} modeli bu veriyle uyumsuz (hisse veya özellik sayısı eğitimdekinden farklı).\n"
            "Veri değiştiyse modeli yeniden eğitin: python src/rl_agent/train.py\n"
            f"Ayrıntı: {exc}"
        )
    return model, vec_env, raw_env, env_params


def evaluate_agent(
    data_dir: str = "data/processed",
    model_dir: str = "models",
    split: str = "test",
    seed: Optional[int] = None,
    checkpoint: str = "best",
    method: str = "rl",
    results_dir: str = "data/results",
):
    os.makedirs(results_dir, exist_ok=True)
    seed = resolve_seed(model_dir, seed)

    prices_df, features_df = load_and_validate_data(
        f"{data_dir}/{split}_prices.csv", f"{data_dir}/{split}_features.csv"
    )
    model, vec_env, raw_env, env_params = _load_seed_artifacts(
        model_dir, seed, checkpoint, prices_df, features_df
    )

    obs = vec_env.reset()
    records, rets, pvs, turns = [], [], [], []
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = vec_env.step(action)
        info = infos[0]

        row = {
            "Date": info["date"],
            "Portfolio_Value": round(info["portfolio_value"], 2),
            "Daily_Return": round(info["step_return"], 8),  # NET getiri (komisyon dahil)
        }
        for name, w in zip(raw_env.asset_names, info["weights"][:-1]):
            row[f"W_{name}"] = round(float(w), 6)
        row["W_CASH"] = round(float(info["weights"][-1]), 6)
        row["Turnover"] = round(info["turnover"], 6)
        row["Commission"] = round(info["commission_cost"], 4)
        records.append(row)

        rets.append(info["step_return"])
        pvs.append(info["portfolio_value"])
        turns.append(info["turnover"])
        if dones[0]:
            break

    return _save_and_report(
        records=records,
        rets=rets,
        pvs=pvs,
        turns=turns,
        prices_df=prices_df,
        env_params=env_params,
        split=split,
        seed_label=f"seed {seed}",
        seed_meta=seed,
        checkpoint=checkpoint,
        method=method,
        results_dir=results_dir,
    )


def evaluate_ensemble(
    data_dir: str = "data/processed",
    model_dir: str = "models",
    split: str = "test",
    seeds: Optional[List[int]] = None,
    checkpoint: str = "best",
    method: str = "rl_ensemble",
    results_dir: str = "data/results",
):
    os.makedirs(results_dir, exist_ok=True)
    seed_list = resolve_ensemble_seeds(model_dir, seeds)

    prices_df, features_df = load_and_validate_data(
        f"{data_dir}/{split}_prices.csv", f"{data_dir}/{split}_features.csv"
    )

    members = []
    base_env_params = None
    for s in seed_list:
        model, vec_env, _, env_params = _load_seed_artifacts(
            model_dir, s, checkpoint, prices_df, features_df
        )
        if base_env_params is None:
            base_env_params = env_params
        elif env_params != base_env_params:
            raise ValueError(
                f"Seed {s} ortam parametreleri ilk seed ({seed_list[0]}) ile uyuşmuyor; ensemble kurulamaz."
            )
        members.append((s, model, vec_env))

    shared_env = PortfolioEnv(prices_df, features_df, **base_env_params)
    raw_obs, _ = shared_env.reset()

    records, rets, pvs, turns = [], [], [], []
    while True:
        # Her üye kendi VecNormalize istatistiğiyle gözlemi ölçekler ve Softmax portföy ağırlığı önerir
        member_weights = []
        for _, model, vec_env in members:
            norm_obs = vec_env.normalize_obs(raw_obs)
            action_s, _ = model.predict(norm_obs, deterministic=True)
            member_weights.append(shared_env._softmax(action_s))

        # Eşit ağırlıklı politika topluluğu (Policy Ensemble) hedef dağılımı
        ensemble_weights = np.mean(member_weights, axis=0)
        ensemble_weights /= np.sum(ensemble_weights)

        # shared_env._softmax(logits) == ensemble_weights olacak şekilde ters Softmax dönüşümü
        ensemble_logits = (
            np.log(np.maximum(ensemble_weights, 1e-12)) / shared_env.action_scale
        ).astype(np.float32)

        raw_obs, _, terminated, truncated, info = shared_env.step(ensemble_logits)

        row = {
            "Date": info["date"],
            "Portfolio_Value": round(info["portfolio_value"], 2),
            "Daily_Return": round(info["step_return"], 8),
        }
        for name, w in zip(shared_env.asset_names, info["weights"][:-1]):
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

    return _save_and_report(
        records=records,
        rets=rets,
        pvs=pvs,
        turns=turns,
        prices_df=prices_df,
        env_params=base_env_params,
        split=split,
        seed_label=f"ensemble {seed_list}",
        seed_meta=seed_list,
        checkpoint=checkpoint,
        method=method,
        results_dir=results_dir,
    )


def _save_and_report(
    *,
    records,
    rets,
    pvs,
    turns,
    prices_df,
    env_params,
    split: str,
    seed_label: str,
    seed_meta,
    checkpoint: str,
    method: str,
    results_dir: str,
):
    out_csv = os.path.join(results_dir, f"{method}_backtest_results.csv")
    results_df = pd.DataFrame(records)
    results_df.to_csv(out_csv, index=False)
    validate_results_file(out_csv)

    m = compute_metrics(rets, pvs, turns)
    m["total_commission"] = float(results_df["Commission"].sum())
    ref = buy_and_hold_reference(prices_df, env_params["window_size"], env_params["commission_rate"])

    print(
        f"\n📊 Backtest ({split}, {seed_label}, {checkpoint} kontrol noktası) — "
        f"{results_df['Date'].iloc[0]} → {results_df['Date'].iloc[-1]}"
    )
    print(
        f"   {method:<16} : {INITIAL_BALANCE:,.0f} → {m['final_value']:,.2f} | getiri %{m['total_return_pct']:+.2f} | "
        f"Sharpe {m['sharpe']:+.2f} | maxDD %{m['max_drawdown_pct']:.1f} | ort. turnover {m['avg_turnover']:.3f} | "
        f"toplam komisyon {m['total_commission']:,.0f}"
    )
    print(
        f"   Eşit ağırlık B&H : getiri %{ref['total_return_pct']:+.2f} | Sharpe {ref['sharpe']:+.2f} | "
        f"maxDD %{ref['max_drawdown_pct']:.1f}"
    )

    summary = {
        "split": split,
        "seed": seed_meta,
        "checkpoint": checkpoint,
        "method": method,
        "first_date": results_df["Date"].iloc[0],
        "last_date": results_df["Date"].iloc[-1],
        "metrics": m,
        "buy_and_hold_reference": ref,
        "env_params": env_params,
    }
    with open(os.path.join(results_dir, f"{method}_backtest_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"✅ Sonuçlar kaydedildi: {out_csv}")
    return results_df, summary


def main():
    ap = argparse.ArgumentParser(description="Eğitilmiş PPO ajanını backtest et")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--seed", type=int, default=None, help="Tekil seed (verilmezse training_summary.json'daki en iyi seed)")
    ap.add_argument("--ensemble", action="store_true", help="Birden fazla seed'in ağırlık ortalamasıyla ensemble çalıştır")
    ap.add_argument("--ensemble-seeds", type=int, nargs="+", default=None, help="Ensemble seed listesi (varsayılan: tümü)")
    ap.add_argument("--checkpoint", choices=["best", "last"], default="best")
    ap.add_argument("--method", default=None, help="Çıktı dosya öneki (varsayılan: rl veya rl_ensemble)")
    ap.add_argument("--results-dir", default="data/results")
    a = ap.parse_args()

    if a.ensemble:
        method = a.method or "rl_ensemble"
        evaluate_ensemble(a.data_dir, a.model_dir, a.split, a.ensemble_seeds, a.checkpoint, method, a.results_dir)
    else:
        method = a.method or "rl"
        evaluate_agent(a.data_dir, a.model_dir, a.split, a.seed, a.checkpoint, method, a.results_dir)


if __name__ == "__main__":
    main()
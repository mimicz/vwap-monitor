#!/usr/bin/env python3
"""
40 檔一般型 ETF 1 分 K「超短天期（1/2/3/5/7/10 分鐘）」爆量統計模型 (etf_short_horizon_vol_ml_20261231.py)
====================================================================================================
檢驗：
  1. 1/2/3/5/7/10 分鐘的爆量事件統計（反轉率、毛反轉/毛延續、平均絕對波動幅度 vs 0.185% 稅費門檻）
  2. 以『爆量事件（前5分均量 ≥ 3x、curr_vol ≥ 50 張）』建立 3 種統計／ML 模型：
     - L2 LogisticRegression（預測「會不會反轉」機率 P(rev)）
     - Ridge Regressor（預測「反向毛報酬 %」；負值代表預測延續）
     - LightGBM（預測反轉機率 + 反向毛報酬，淺樹強正則防過擬合）
  3. 特徵包含「相對於 0050 的同步偏離（ETF 套利回歸假說）」、爆量強度、K 棒影線、
     急漲急跌動能、日內高低位置、VWAP 偏離、波動度與時間。
  4. 嚴格依日期切分 Train(60%) / Val(20%) / Test(20%, 完全盲測)，
     同時回報：
     - 統計預測力：ROC-AUC、準確率、毛報酬（檢驗「有沒有真實微結構訊號」）
     - 實戰可賺性：扣 ETF 來回稅費 0.185%（0 滑價 & 0.5 檔滑價）後之淨報酬與日群聚 t 值
     - 同時評估「高 P(rev) 反向做」與「低 P(rev) 順勢做」（雙邊檢驗！）

純本機讀取 data/1m/*.csv，無網路、無下單。
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_1M = REPO_ROOT / "data" / "1m"
RT_COST_PCT = (0.001425 * 0.30 * 2 + 0.0010) * 100.0  # 0.1855%
HORIZONS = [1, 2, 3, 5, 7, 10]
COOLDOWN = 5  # 短週期用 5 分鐘冷卻，保留更多獨立爆量樣本


def etf_tick(p: np.ndarray) -> np.ndarray:
    return np.where(p < 50.0, 0.01, 0.05)


def load_1m() -> pd.DataFrame:
    parts = []
    for fp in sorted(DATA_1M.glob("*.csv")):
        sym = fp.stem.upper()
        if sym.endswith(("L", "R", "B", "D")):
            continue
        df = pd.read_csv(fp, encoding="utf-8-sig")
        if df.empty:
            continue
        df["date"] = df["date"].astype(str).str[:10]
        df["time"] = df["time"].astype(str).str[:5]
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df = df[df["close"] > 0].copy()
        df["hh"] = df["time"].str[:2].astype(np.int32)
        df["mm"] = df["time"].str[3:5].astype(np.int32)
        df["min_idx"] = (df["hh"] - 9) * 60 + df["mm"]
        # 僅連續盤 09:00 ~ 13:24
        df = df[(df["min_idx"] >= 0) & (df["min_idx"] <= 264)].copy()
        df = df.sort_values(["date", "time"]).drop_duplicates(["date", "time"]).reset_index(drop=True)
        df["symbol"] = sym
        parts.append(df[["symbol", "date", "time", "min_idx", "open", "high", "low", "close", "volume"]])
    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["symbol", "date", "time"]).reset_index(drop=True)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    # 先建 0050 同步 1m / 5m 報酬
    m50 = panel[panel["symbol"] == "0050"][["date", "time", "open", "close"]].copy()
    m50 = m50.sort_values(["date", "time"]).reset_index(drop=True)
    g50 = m50.groupby("date", sort=False)
    m50["m50_ret_1m"] = (m50["close"] / (m50["open"] + 1e-9) - 1.0) * 100.0
    m50["m50_ret_5m"] = (m50["close"] / (g50["close"].shift(5) + 1e-9) - 1.0) * 100.0
    m50["m50_ret_10m"] = (m50["close"] / (g50["close"].shift(10) + 1e-9) - 1.0) * 100.0
    panel = panel.merge(m50[["date", "time", "m50_ret_1m", "m50_ret_5m", "m50_ret_10m"]], on=["date", "time"], how="left")

    g = panel.groupby(["symbol", "date"], sort=False)
    panel["prev_vol"] = g["volume"].shift(1)
    panel["ma5_vol"] = g["volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    panel["ma20_vol"] = g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    panel["std20_vol"] = g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).std())
    panel["ratio_prev1"] = np.where(panel["prev_vol"] >= 10, panel["volume"] / panel["prev_vol"], np.nan)
    panel["ratio_ma5"] = np.where(panel["ma5_vol"] >= 10, panel["volume"] / panel["ma5_vol"], np.nan)
    panel["ratio_ma20"] = np.where(panel["ma20_vol"] >= 10, panel["volume"] / panel["ma20_vol"], np.nan)
    panel["vol_z_20"] = (panel["volume"] - panel["ma20_vol"]) / (panel["std20_vol"] + 1e-6)
    panel["zero_vol_prev5"] = g["volume"].transform(lambda s: (s.shift(1) <= 0).rolling(5, min_periods=1).mean())

    # 累計 VWAP / sigma（嚴格因果）
    tp = (panel["high"] + panel["low"] + panel["close"]) / 3.0
    panel["_pv"] = tp * panel["volume"]
    panel["_pv2"] = (tp ** 2) * panel["volume"]
    cv = g["volume"].cumsum()
    cpv = panel.groupby(["symbol", "date"], sort=False)["_pv"].cumsum()
    cpv2 = panel.groupby(["symbol", "date"], sort=False)["_pv2"].cumsum()
    safe_v = np.where(cv > 0, cv, np.nan)
    vwap = np.where(cv > 0, cpv / safe_v, panel["close"])
    var = np.maximum(0.0, np.where(cv > 0, cpv2 / safe_v - vwap ** 2, 0.0))
    sigma = np.maximum(np.sqrt(var), vwap * 0.003)

    dhi = g["high"].cummax()
    dlo = g["low"].cummin()
    pos_day = (panel["close"] - dlo) / (dhi - dlo + 1e-9)

    # 方向與 K 棒幾何
    d = np.sign(panel["close"] - panel["open"])  # +1 紅 / -1 黑 / 0 十字
    panel["bar_dir"] = d
    span = panel["high"] - panel["low"] + 1e-9
    bar_ret = (panel["close"] / (panel["open"] + 1e-9) - 1.0) * 100.0
    up_wick = (panel["high"] - np.maximum(panel["open"], panel["close"])) / span
    dn_wick = (np.minimum(panel["open"], panel["close"]) - panel["low"]) / span

    # 有號特徵（對齊原 K 棒方向：正值代表「順原方向已衝很遠／不利影線大」）
    panel["log_vol"] = np.log1p(panel["volume"])
    panel["log_r_prev1"] = np.log1p(np.clip(panel["ratio_prev1"].fillna(1.0), 0, 500))
    panel["log_r_ma5"] = np.log1p(np.clip(panel["ratio_ma5"].fillna(1.0), 0, 500))
    panel["log_r_ma20"] = np.log1p(np.clip(panel["ratio_ma20"].fillna(1.0), 0, 500))
    panel["abs_bar_ret"] = np.abs(bar_ret)
    panel["bar_range_pct"] = (panel["high"] - panel["low"]) / (panel["close"] + 1e-9) * 100.0
    panel["signed_body_ratio"] = np.where(d == 1, (panel["close"] - panel["low"]) / span, (panel["high"] - panel["close"]) / span)
    panel["adv_wick_ratio"] = np.where(d == 1, up_wick, dn_wick)    # 紅K上影／黑K下影
    panel["opp_wick_ratio"] = np.where(d == 1, dn_wick, up_wick)
    panel["signed_pos_day"] = np.where(d == 1, pos_day, 1.0 - pos_day)
    panel["signed_vwap_z"] = d * ((panel["close"] - vwap) / (sigma + 1e-9))
    panel["signed_vwap_dist"] = d * ((panel["close"] / (vwap + 1e-9) - 1.0) * 100.0)
    panel["dist_ext_pct"] = np.where(
        d == 1,
        (dhi - panel["close"]) / (panel["close"] + 1e-9) * 100.0,
        (panel["close"] - dlo) / (panel["close"] + 1e-9) * 100.0,
    )

    for lag in (1, 3, 5, 10, 15):
        r = (panel["close"] / (g["close"].shift(lag) + 1e-9) - 1.0) * 100.0
        panel[f"s_prev_{lag}m"] = d * r

    # 短期波動度（過去 10m 平均單根振幅）
    panel["atr_10m_pct"] = panel.groupby(["symbol", "date"], sort=False)["bar_range_pct"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).mean()
    )
    panel["tick_pct"] = etf_tick(panel["close"].to_numpy()) / panel["close"].to_numpy() * 100.0
    panel["price_log"] = np.log(panel["close"].to_numpy())

    # 同步 0050 套利偏離（ETF 單獨衝出去而 0050 沒動 → 是否快速拉回？）
    panel["s_m50_1m"] = d * panel["m50_ret_1m"]
    panel["s_m50_5m"] = d * panel["m50_ret_5m"]
    panel["s_m50_10m"] = d * panel["m50_ret_10m"]
    panel["s_rel_imp_1m"] = d * (bar_ret - panel["m50_ret_1m"])
    panel["s_rel_imp_5m"] = panel["s_prev_5m"] - panel["s_m50_5m"]

    # 因果進場價 = i+1 開盤；出場價 = close[i+H]（精確 H 分鐘）
    ep = g["open"].shift(-1)
    panel["entry_open"] = ep
    panel["ep_tick_pct"] = (etf_tick(ep.to_numpy()) / np.where(ep > 0, ep, np.nan)) * 100.0
    # 另算「收盤對收盤」供診斷參考（不做交易判斷）
    for h in HORIZONS:
        px = g["close"].shift(-h)
        raw_ret = (px / (ep + 1e-9) - 1.0) * 100.0
        panel[f"fade_{h}m"] = -raw_ret * d   # 正 = 反轉賺錢
        panel[f"abs_{h}m"] = np.abs(raw_ret)
    panel = panel.drop(columns=["_pv", "_pv2"])
    print(f"特徵建置完成：{len(panel):,} 根（{time.time()-t0:.1f}s）")
    return panel


FEAT_COLS = [
    "bar_dir", "min_idx", "log_vol", "log_r_prev1", "log_r_ma5", "log_r_ma20", "vol_z_20", "zero_vol_prev5",
    "abs_bar_ret", "bar_range_pct", "signed_body_ratio", "adv_wick_ratio", "opp_wick_ratio",
    "signed_pos_day", "signed_vwap_z", "signed_vwap_dist", "dist_ext_pct",
    "s_prev_1m", "s_prev_3m", "s_prev_5m", "s_prev_10m", "s_prev_15m",
    "atr_10m_pct", "tick_pct", "price_log",
    "s_m50_1m", "s_m50_5m", "s_m50_10m", "s_rel_imp_1m", "s_rel_imp_5m",
]


def apply_cooldown(df: pd.DataFrame, cooldown: int = COOLDOWN) -> pd.DataFrame:
    if df.empty:
        return df
    syms = df["symbol"].to_numpy()
    dates = df["date"].to_numpy()
    mins = df["min_idx"].to_numpy()
    keep = np.zeros(len(df), dtype=bool)
    last_k = None
    last_m = -9999
    for i in range(len(df)):
        k = (syms[i], dates[i])
        m = mins[i]
        if k != last_k or m - last_m >= cooldown:
            keep[i] = True
            last_k = k
            last_m = m
    return df.loc[keep].reset_index(drop=True)


def daily_t(dates: np.ndarray, vals: np.ndarray) -> Tuple[float, float]:
    tmp = pd.DataFrame({"d": dates, "v": vals}).dropna()
    if tmp.empty:
        return 0.0, 0.0
    dm = tmp.groupby("d")["v"].mean().to_numpy()
    mu = float(np.mean(dm))
    if len(dm) < 2:
        return mu, 0.0
    sd = float(np.std(dm, ddof=1))
    return mu, (mu / (sd / math.sqrt(len(dm))) if sd > 0 else 0.0)


def main() -> int:
    panel = load_1m()
    df = build_features(panel)

    # 僅保留 09:05 ~ 13:10（確保 +10m 在連續盤內），且排除十字線（bar_dir == 0）
    elig = df[
        (df["min_idx"] >= 5)
        & (df["min_idx"] <= 250)
        & (df["bar_dir"] != 0)
        & (df["entry_open"] > 0)
        & (df["fade_10m"].notna())
    ].copy()

    # ── 一、短天期純爆量統計（1 / 2 / 3 / 5 / 7 / 10 分鐘）──
    print("\n" + "=" * 124)
    print(f"【一、短天期純爆量統計（curr_vol ≥ 50 張，前5分均量 ≥ 5x，{COOLDOWN}m冷卻）vs 全體基準｜來回稅費 {RT_COST_PCT:.3f}%】")
    print("=" * 124)
    sp5 = apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 5)])
    sp3 = apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 3)])
    sp1_5 = apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_prev1"] >= 5)])
    print(f"樣本數：基準={len(elig):,}｜前5分≥3x={len(sp3):,}｜前5分≥5x={len(sp5):,}｜前1分≥5x={len(sp1_5):,}")
    print(f"  {'週期':<4} {'平均|波動|':>9} | {'基準毛反轉':>10} {'基準反轉率':>10} | {'前5分≥5x毛反轉':>13} {'反轉率':>7} {'扣稅費(0滑)':>11} {'日t':>7} | {'前1分≥5x毛反轉':>13} {'扣稅費(0滑)':>11}")
    for h in HORIZONS:
        col = f"fade_{h}m"
        abs_m = float(sp5[f"abs_{h}m"].mean())
        b_mu = float(elig[col].mean())
        b_wr = float((elig[col] > 0).mean() * 100)
        s5_mu = float(sp5[col].mean())
        s5_wr = float((sp5[col] > 0).mean() * 100)
        s5_net = s5_mu - RT_COST_PCT
        _, s5_t = daily_t(sp5["date"].to_numpy(), sp5[col].to_numpy() - RT_COST_PCT)
        s1_mu = float(sp1_5[col].mean())
        s1_net = s1_mu - RT_COST_PCT
        print(
            f"  +{h:<2}m {abs_m:>8.3f}% | {b_mu:>+9.4f}% {b_wr:>9.1f}% | "
            f"{s5_mu:>+12.4f}% {s5_wr:>6.1f}% {s5_net:>+10.4f}% {s5_t:>+7.2f} | "
            f"{s1_mu:>+12.4f}% {s1_net:>+10.4f}%"
        )

    # ── 二、統計與 ML 建模（嚴格時間切分 Train 60% / Val 20% / Test 20% 盲測）──
    dates = sorted(elig["date"].unique())
    tr_end = dates[int(len(dates) * 0.60)]
    va_end = dates[int(len(dates) * 0.80)]
    print("\n" + "=" * 124)
    print(f"【二、統計／ML 模型（樣本：前5分均量≥3x & curr_vol≥50張，{len(sp3):,} 筆）】")
    print(f"嚴格時間切分：Train <= {tr_end} | Val {tr_end} < d <= {va_end} | Test > {va_end}（完全盲測）")
    print("=" * 124)

    X_raw = sp3[FEAT_COLS].to_numpy(dtype=np.float32)
    X_raw = np.where(np.isfinite(X_raw), X_raw, np.nan)
    d_arr = sp3["date"].to_numpy()
    m_tr = d_arr <= tr_end
    m_va = (d_arr > tr_end) & (d_arr <= va_end)
    m_te = d_arr > va_end
    tick_pct = sp3["ep_tick_pct"].to_numpy()

    # 只用 Train 算補值與標準化
    med = np.nanmedian(X_raw[m_tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isnan(X_raw), med, X_raw)
    sc = StandardScaler()
    X_sc_tr = sc.fit_transform(X_imp[m_tr])
    X_sc_va = sc.transform(X_imp[m_va])
    X_sc_te = sc.transform(X_imp[m_te])

    summary_rows = []
    for h in HORIZONS:
        col = f"fade_{h}m"
        y_ret = sp3[col].to_numpy(dtype=np.float64)
        y_bin = (y_ret > 0).astype(np.int32)
        y_tr, y_va, y_te = y_ret[m_tr], y_ret[m_va], y_ret[m_te]
        yb_tr, yb_va, yb_te = y_bin[m_tr], y_bin[m_va], y_bin[m_te]
        dt_te = d_arr[m_te]
        tk_te = tick_pct[m_te]

        # 1) Logistic Regression（分類：會反轉 vs 會延續）
        clf_lr = LogisticRegression(C=0.05, max_iter=500)
        clf_lr.fit(X_sc_tr, yb_tr)
        p_lr_va = clf_lr.predict_proba(X_sc_va)[:, 1]
        p_lr_te = clf_lr.predict_proba(X_sc_te)[:, 1]

        # 2) Ridge Regressor（迴歸：反向毛報酬 %）
        reg_rg = Ridge(alpha=2000.0)
        reg_rg.fit(X_sc_tr, y_tr)
        r_rg_va = reg_rg.predict(X_sc_va)
        r_rg_te = reg_rg.predict(X_sc_te)

        # 3) LightGBM Classifier（淺樹強正則）
        clf_lgb = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        clf_lgb.fit(
            X_raw[m_tr], yb_tr,
            eval_set=[(X_raw[m_va], yb_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        p_lgb_va = clf_lgb.predict_proba(X_raw[m_va])[:, 1]
        p_lgb_te = clf_lgb.predict_proba(X_raw[m_te])[:, 1]

        # 4) LightGBM Regressor（直接預測反向毛報酬 %）
        reg_lgb = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        reg_lgb.fit(
            X_raw[m_tr], y_tr,
            eval_set=[(X_raw[m_va], y_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        r_lgb_va = reg_lgb.predict(X_raw[m_va])
        r_lgb_te = reg_lgb.predict(X_raw[m_te])

        print(f"\n  --- 未來 +{h} 分鐘（Test n={len(y_te):,}｜實際反轉率={yb_te.mean()*100:.1f}%｜全部反向毛均={y_te.mean():+.4f}%）---")
        for mname, sc_va, sc_te in (
            ("LogReg", p_lr_va, p_lr_te),
            ("Ridge", r_rg_va, r_rg_te),
            ("LGB-Clf", p_lgb_va, p_lgb_te),
            ("LGB-Reg", r_lgb_va, r_lgb_te),
        ):
            auc = roc_auc_score(yb_te, sc_te)
            # 同時看「最高 5%（最強看反轉 → 反向做）」與「最低 5%（最強看延續 → 順勢做）」
            q_hi_va = float(np.quantile(sc_va, 0.95))
            q_lo_va = float(np.quantile(sc_va, 0.05))
            m_fade = sc_te >= q_hi_va
            m_cont = sc_te <= q_lo_va
            # 反向做（賭轉折）
            fg = float(np.mean(y_te[m_fade])) if m_fade.sum() >= 20 else float("nan")
            fwr = float(np.mean(yb_te[m_fade]) * 100) if m_fade.sum() >= 20 else float("nan")
            fn0 = fg - RT_COST_PCT
            fn05 = float(np.mean(y_te[m_fade] - RT_COST_PCT - tk_te[m_fade])) if m_fade.sum() >= 20 else float("nan")
            _, ft0 = daily_t(dt_te[m_fade], y_te[m_fade] - RT_COST_PCT) if m_fade.sum() >= 20 else (0, 0)
            # 順勢做（賭延續：毛報酬 = -y_te）
            cg = float(np.mean(-y_te[m_cont])) if m_cont.sum() >= 20 else float("nan")
            cwr = float(np.mean((1 - yb_te[m_cont])) * 100) if m_cont.sum() >= 20 else float("nan")
            cn0 = cg - RT_COST_PCT
            cn05 = float(np.mean(-y_te[m_cont] - RT_COST_PCT - tk_te[m_cont])) if m_cont.sum() >= 20 else float("nan")
            _, ct0 = daily_t(dt_te[m_cont], -y_te[m_cont] - RT_COST_PCT) if m_cont.sum() >= 20 else (0, 0)
            print(
                f"    {mname:<8} AUC={auc:.4f} | "
                f"Top5%反向(n={int(m_fade.sum()):>4}): 勝{fwr:>4.1f}% 毛{fg:>+.4f}% 淨0滑{fn0:>+.4f}%(t={ft0:>+.2f}) 淨0.5滑{fn05:>+.4f}% | "
                f"Bot5%順勢(n={int(m_cont.sum()):>4}): 勝{cwr:>4.1f}% 毛{cg:>+.4f}% 淨0滑{cn0:>+.4f}%(t={ct0:>+.2f}) 淨0.5滑{cn05:>+.4f}%"
            )
            summary_rows.append({
                "h": h, "model": mname, "auc": auc,
                "fade_n": int(m_fade.sum()), "fade_wr": fwr, "fade_gross": fg, "fade_net0": fn0, "fade_t0": ft0, "fade_net05": fn05,
                "cont_n": int(m_cont.sum()), "cont_wr": cwr, "cont_gross": cg, "cont_net0": cn0, "cont_t0": ct0, "cont_net05": cn05,
            })
        # 印 LGB-Reg Top 5 特徵與 Ridge Top 5 權重（只在 1m, 5m, 10m 印，省版面）
        if h in (1, 5, 10):
            imp = reg_lgb.feature_importances_
            ti = np.argsort(imp)[::-1][:6]
            print("    ↳ LGB-Reg Top特徵:", ", ".join(FEAT_COLS[k] for k in ti))
            co = reg_rg.coef_
            ci = np.argsort(np.abs(co))[::-1][:6]
            print("    ↳ Ridge   Top權重:", ", ".join(f"{FEAT_COLS[k]}({co[k]:+.4f})" for k in ci))

    # ── 三、若更極端（ValTop1% / Top0.5%）能蓋過 0.185% 稅費嗎？──
    print("\n" + "=" * 124)
    print("【三、極端高信心檢驗：LGB-Reg 只做 Val 最極端的 Top 1% 與 Top 0.5%（Test 盲測）】")
    print("=" * 124)
    for h in (1, 3, 5, 7, 10):
        col = f"fade_{h}m"
        y_ret = sp3[col].to_numpy(dtype=np.float64)
        y_tr, y_va, y_te = y_ret[m_tr], y_ret[m_va], y_ret[m_te]
        dt_te = d_arr[m_te]
        reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        reg.fit(X_raw[m_tr], y_tr, eval_set=[(X_raw[m_va], y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
        pva = reg.predict(X_raw[m_va])
        pte = reg.predict(X_raw[m_te])
        for q in (0.99, 0.995):
            mf = pte >= float(np.quantile(pva, q))
            mc = pte <= float(np.quantile(pva, 1.0 - q))
            fg = float(np.mean(y_te[mf])) if mf.sum() >= 5 else float("nan")
            cg = float(np.mean(-y_te[mc])) if mc.sum() >= 5 else float("nan")
            _, ft = daily_t(dt_te[mf], y_te[mf] - RT_COST_PCT) if mf.sum() >= 5 else (0, 0)
            _, ct = daily_t(dt_te[mc], -y_te[mc] - RT_COST_PCT) if mc.sum() >= 5 else (0, 0)
            print(
                f"  +{h:<2}m Top{(1-q)*100:>3.1f}% | "
                f"反向(n={int(mf.sum()):>3}): 毛{fg:>+.4f}% 淨0滑{fg-RT_COST_PCT:>+.4f}%(t={ft:>+.2f}) | "
                f"順勢(n={int(mc.sum()):>3}): 毛{cg:>+.4f}% 淨0滑{cg-RT_COST_PCT:>+.4f}%(t={ct:>+.2f})"
            )

    out_csv = Path(__file__).resolve().parent / "etf_short_horizon_vol_ml_20261231.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 彙總已寫入：{out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

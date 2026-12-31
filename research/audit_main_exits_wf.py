#!/usr/bin/env python3
"""稽核 LGB(5m) Bot5% 順勢 & 純爆量(≥5x) 順勢 搭配『只設SL1.8%+抱EOD / 完整legacy / 純抱EOD』：
   檢查 0050 日內趨勢、LONG/SHORT 拆解、以及 3 段滾動 Walk-Forward 是否跨期穩定。"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import etf_short_horizon_vol_ml_20261231 as base
import etf_main_exits_on_vol_ml_20261231 as mx

panel = base.load_1m()
df = base.build_features(panel)
df = mx.add_vwap_and_5m_flags(df)
df["_pos_in_day"] = df.groupby(["symbol", "date"], sort=False).cumcount()
g = df.groupby(["symbol", "date"], sort=False)
ep = df["entry_open"].to_numpy()
d = df["bar_dir"].to_numpy()
df["fade_30m"] = -((g["close"].shift(-30).to_numpy() / (ep + 1e-9) - 1.0) * 100.0) * d
elig = df[(df["min_idx"] >= 5) & (df["min_idx"] <= 220) & (df["bar_dir"] != 0) & (df["entry_open"] > 0) & df["fade_30m"].notna()].copy()
sp3 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 3)], 5)
sp5 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 5)], 5)

dates = sorted(elig["date"].unique())
tr_end = dates[int(len(dates) * 0.60)]
va_end = dates[int(len(dates) * 0.80)]
print(f"日期範圍：{dates[0]} ~ {dates[-1]}（共 {len(dates)} 日）| Tr<={tr_end} | Va<={va_end}")

m50 = panel[panel["symbol"] == "0050"].groupby("date").agg(o=("open", "first"), c=("close", "last"))
m50["intra"] = (m50["c"] / m50["o"] - 1.0) * 100.0
for nm, sub in [("Train", m50.loc[:tr_end]), ("Val", m50.loc[tr_end:va_end].iloc[1:]), ("Test", m50.loc[va_end:].iloc[1:])]:
    print(f"  0050 日內(開→收) {nm:<5} ({len(sub):>2}d): mean={sub['intra'].mean():+.3f}% up={(sub['intra'] > 0).mean() * 100:.0f}%")

day_idx_all = mx.build_day_index(df)

print("\n=== 純爆量(≥5x) 順勢：Train / Val / Test × LONG/SHORT（slip=0.5，只設SL1.8%+抱EOD）===")
for nm, msk in [("Train", sp5["date"] <= tr_end), ("Val", (sp5["date"] > tr_end) & (sp5["date"] <= va_end)), ("Test", sp5["date"] > va_end)]:
    ev = sp5.loc[msk].copy()
    ev["_trade_side"] = ev["bar_dir"].astype(np.int32)
    for slbl, ssub in [("ALL", ev), ("LONG", ev[ev["_trade_side"] == 1]), ("SHORT", ev[ev["_trade_side"] == -1])]:
        r = mx.eval_group(ssub, day_idx_all, {"sl_pct": 1.8}, 0.5)
        if r["n"]:
            print(f"  {nm:<5} {slbl:<5} n={r['n']:>4} d={r['days']:>2} wr={r['wr']:>5.1f}% net={r['net']:>+.3f}% day={r['day_mean']:>+.3f}% t={r['t_daily']:>+.2f} exBest={r['ex_best']:>+.3f}%")

print("\n=== 3 段滾動 Walk-Forward：LGB(5m) Bot5% 順勢（slip=0.5）===")
X_raw = np.where(np.isfinite(sp3[base.FEAT_COLS].to_numpy(dtype=np.float32)), sp3[base.FEAT_COLS].to_numpy(dtype=np.float32), np.nan)
y5 = sp3["fade_5m"].to_numpy(dtype=np.float64)
d_arr = sp3["date"].to_numpy()
cuts = [int(len(dates) * 0.4), int(len(dates) * 0.6), int(len(dates) * 0.8), len(dates)]
for fi in range(3):
    t_cut = dates[cuts[fi] - 1]
    v_end = dates[cuts[fi + 1] - 1]
    ftr = d_arr <= t_cut
    fte = (d_arr > t_cut) & (d_arr <= v_end)
    reg = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    reg.fit(X_raw[ftr], y5[ftr])
    ql = float(np.quantile(reg.predict(X_raw[ftr]), 0.05))
    ev = sp3.loc[fte].copy()
    ev = ev.loc[reg.predict(X_raw[fte]) <= ql].copy()
    ev["_trade_side"] = ev["bar_dir"].astype(np.int32)
    pct_long = (ev["_trade_side"] == 1).mean() * 100 if len(ev) else 0
    print(f"  Fold{fi+1} ({t_cut} ~ {v_end}, LONG佔 {pct_long:.0f}%):")
    for elbl, ecfg in [
        ("只設SL1.8%+抱EOD", {"sl_pct": 1.8}),
        ("只看長影線警戒+EOD", {"use_warn": True}),
        ("純抱EOD", {}),
        ("只看VWAP停損+EOD", {"use_vwap_sl": True}),
        ("完整legacy", {"tp_pct": 2.5, "sl_pct": 1.8, "use_band_tp": True, "use_vwap_sl": True}),
        ("固定TP1.0/SL1.8", {"tp_pct": 1.0, "sl_pct": 1.8}),
    ]:
        r = mx.eval_group(ev, day_idx_all, ecfg, 0.5)
        if r["n"]:
            print(f"    {elbl:<16} n={r['n']:>4} d={r['days']:>2} wr={r['wr']:>5.1f}% net={r['net']:>+.3f}% day={r['day_mean']:>+.3f}% t={r['t_daily']:>+.2f} exBest={r['ex_best']:>+.3f}%")

print("\n=== 3 段滾動 Walk-Forward：LGB(30m) Bot5% 順勢（slip=0.5）===")
y30 = sp3["fade_30m"].to_numpy(dtype=np.float64)
for fi in range(3):
    t_cut = dates[cuts[fi] - 1]
    v_end = dates[cuts[fi + 1] - 1]
    ftr = d_arr <= t_cut
    fte = (d_arr > t_cut) & (d_arr <= v_end)
    reg = lgb.LGBMRegressor(
        n_estimators=200, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    reg.fit(X_raw[ftr], y30[ftr])
    ql = float(np.quantile(reg.predict(X_raw[ftr]), 0.05))
    ev = sp3.loc[fte].copy()
    ev = ev.loc[reg.predict(X_raw[fte]) <= ql].copy()
    ev["_trade_side"] = ev["bar_dir"].astype(np.int32)
    pct_long = (ev["_trade_side"] == 1).mean() * 100 if len(ev) else 0
    print(f"  Fold{fi+1} ({t_cut} ~ {v_end}, LONG佔 {pct_long:.0f}%):")
    for elbl, ecfg in [("只設SL1.8%+抱EOD", {"sl_pct": 1.8}), ("純抱EOD", {}), ("完整legacy", {"tp_pct": 2.5, "sl_pct": 1.8, "use_band_tp": True, "use_vwap_sl": True})]:
        r = mx.eval_group(ev, day_idx_all, ecfg, 0.5)
        if r["n"]:
            print(f"    {elbl:<16} n={r['n']:>4} d={r['days']:>2} wr={r['wr']:>5.1f}% net={r['net']:>+.3f}% day={r['day_mean']:>+.3f}% t={r['t_daily']:>+.2f} exBest={r['ex_best']:>+.3f}%")

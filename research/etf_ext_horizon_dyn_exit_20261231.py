#!/usr/bin/env python3
"""
40 檔一般型 ETF 1 分 K：延伸持有期（20m / 30m / 60m / EOD）＋ 動態出場／移動停利／模型動態平倉測試
(etf_ext_horizon_dyn_exit_20261231.py)
====================================================================================================
延續 etf_short_horizon_vol_ml_20261231.py：
  1. 檢驗 H = 10m / 20m / 30m / 60m / EOD 的純爆量統計與 Ridge / LGB-Reg 預測力（Test 完全盲測）
  2. 在『相同進場訊號（LGB-Reg 最高信心 Bot5% 順勢 & Top5% 反向，門檻僅在 Val 挑選）』上，
     逐根（1 分 K）比較 6 種出場策略：
       - Fixed 30m（固定 30 分鐘）
       - Fixed EOD（抱到 13:30 集合競價，0 出場滑價）
       - Trail 0.30%（移動停損：自最高有利價回吐 0.30%）
       - Trail 0.50%（移動停損：自最高有利價回吐 0.50%）
       - BE+Trail（初始停損 -0.50%；毛賺達 +0.25% 後停損上移至 +0.20% 保本覆蓋稅費，再移動停損 0.30%）
       - Model-Exit（模型動態出場：持倉期間每 1 分鐘用 LGB 預測未來 5m 順向毛報酬；
                     若預期轉負 < 0.0% 則下一根開盤提前平倉，硬停損 -0.80%，否則抱到 13:30）
  3. 嚴格因果、官方 ETF 檔位（<50: 0.01, >=50: 0.05）、ETF 稅 0.10%、3 折手續費、日群聚 t 值、
     並對任何帳面為正的組合做「拔除最賺日」稽核。

純本機讀取 data/1m/*.csv，無網路、無下單。
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import etf_short_horizon_vol_ml_20261231 as base

RT_COST_PCT = base.RT_COST_PCT
EXT_HORIZONS = [10, 20, 30, 60]  # 另加 EOD (13:30)
COOLDOWN = 5


def add_ext_horizons(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["symbol", "date"], sort=False)
    ep = df["entry_open"].to_numpy()
    d = df["bar_dir"].to_numpy()
    for h in EXT_HORIZONS:
        px = g["close"].shift(-h).to_numpy()
        raw = (px / (ep + 1e-9) - 1.0) * 100.0
        df[f"fade_{h}m"] = -raw * d
        df[f"abs_{h}m"] = np.abs(raw)
    px_eod = g["close"].transform("last").to_numpy()
    raw_eod = (px_eod / (ep + 1e-9) - 1.0) * 100.0
    df["fade_eod"] = -raw_eod * d
    df["abs_eod"] = np.abs(raw_eod)
    # 供模型動態出場用：任意 1m K 棒『往後 5m』毛報酬（以絕對做多方向表示）
    px5 = g["close"].shift(-5).to_numpy()
    df["fwd_long_5m"] = (px5 / (ep + 1e-9) - 1.0) * 100.0
    return df


def build_day_index(df: pd.DataFrame) -> Dict[Tuple[str, str], dict]:
    """預建每個 (symbol, date) 的 numpy 陣列，讓逐根 1m 模擬飛快。"""
    out: Dict[Tuple[str, str], dict] = {}
    syms = df["symbol"].to_numpy()
    dates = df["date"].to_numpy()
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    mins = df["min_idx"].to_numpy(dtype=np.int32)
    p5_long = df["_pred_long_5m"].to_numpy(dtype=np.float32) if "_pred_long_5m" in df.columns else None

    n = len(df)
    changed = np.empty(n, dtype=bool)
    changed[0] = True
    changed[1:] = (syms[1:] != syms[:-1]) | (dates[1:] != dates[:-1])
    bounds = np.flatnonzero(changed)
    ends = np.append(bounds[1:], n)
    for s_i, e_i in zip(bounds, ends):
        out[(syms[s_i], dates[s_i])] = {
            "o": opens[s_i:e_i],
            "h": highs[s_i:e_i],
            "l": lows[s_i:e_i],
            "c": closes[s_i:e_i],
            "m": mins[s_i:e_i],
            "p5l": p5_long[s_i:e_i] if p5_long is not None else None,
        }
    return out


def sim_dynamic_exit(
    day: dict,
    sig_bar_idx: int,
    trade_side: int,     # +1 做多, -1 做空
    mode: str,
    slip_ticks: float,
) -> Optional[Tuple[float, float, float]]:
    """
    從 sig_bar_idx+1 開盤進場，逐根 1m 模擬出場。
    回傳 (gross_pct, net_pct, tick_pct) 或 None（無法進場）。
    """
    o, h, l, c, m = day["o"], day["h"], day["l"], day["c"], day["m"]
    p5l = day["p5l"]
    n = len(o)
    ei = sig_bar_idx + 1
    if ei >= n - 1 or o[ei] <= 0:
        return None
    t_in = 0.01 if o[ei] < 50.0 else 0.05
    ep = o[ei] + trade_side * slip_ticks * t_in
    best = ep
    stop: Optional[float] = None
    be_active = False
    if mode == "be_trail":
        stop = ep * (1.0 - trade_side * 0.0050)
    elif mode == "model_exit":
        stop = ep * (1.0 - trade_side * 0.0080)

    exit_px = c[-1]
    exit_is_eod = True
    pending_model_exit = False

    for j in range(ei, n):
        # 執行上一根模型決定的提前平倉（本根開盤）
        if pending_model_exit:
            tj = 0.01 if o[j] < 50.0 else 0.05
            exit_px = o[j] - trade_side * slip_ticks * tj
            exit_is_eod = False
            break

        # 盤中停損／移動停損檢查（用上一根收盤更新後的 stop）
        if stop is not None and j > ei:
            hit = (l[j] <= stop) if trade_side == 1 else (h[j] >= stop)
            if hit:
                raw_x = (min(stop, o[j]) if trade_side == 1 else max(stop, o[j]))
                tj = 0.01 if raw_x < 50.0 else 0.05
                exit_px = raw_x - trade_side * slip_ticks * tj
                exit_is_eod = False
                break

        # 固定時間出場
        if mode == "fixed_30m" and m[j] >= m[ei] + 30:
            tj = 0.01 if c[j] < 50.0 else 0.05
            exit_px = c[j] - trade_side * slip_ticks * tj
            exit_is_eod = False
            break

        # 到最後一根（13:30 集合競價 / 收盤，不計出場價差滑價）
        if j == n - 1:
            exit_px = c[j]
            exit_is_eod = True
            break

        # 收盤後更新移動停損／模型出場（嚴格只用於下一根 j+1）
        if trade_side == 1:
            if h[j] > best:
                best = h[j]
            if mode == "trail_03":
                ns = best * (1.0 - 0.0030)
                stop = ns if stop is None else max(stop, ns)
            elif mode == "trail_05":
                ns = best * (1.0 - 0.0050)
                stop = ns if stop is None else max(stop, ns)
            elif mode == "be_trail":
                if not be_active and (best / ep - 1.0) >= 0.0025:
                    be_active = True
                    stop = max(stop, ep * 1.0020)
                if be_active:
                    stop = max(stop, best * (1.0 - 0.0030))
        else:
            if l[j] < best:
                best = l[j]
            if mode == "trail_03":
                ns = best * (1.0 + 0.0030)
                stop = ns if stop is None else min(stop, ns)
            elif mode == "trail_05":
                ns = best * (1.0 + 0.0050)
                stop = ns if stop is None else min(stop, ns)
            elif mode == "be_trail":
                if not be_active and (1.0 - best / ep) >= 0.0025:
                    be_active = True
                    stop = min(stop, ep * 0.9980)
                if be_active:
                    stop = min(stop, best * (1.0 + 0.0030))

        # 模型動態出場：持倉至少滿 1 分鐘後，若模型預測未來 5m 順向毛報酬 < 0.0% → 下一根平倉
        if mode == "model_exit" and p5l is not None and j >= ei:
            pred_rem = trade_side * float(p5l[j])
            if pred_rem < 0.0:
                pending_model_exit = True

    gross = trade_side * (exit_px / ep - 1.0) * 100.0
    net = gross - RT_COST_PCT
    return gross, net, (t_in / ep) * 100.0


def eval_exit_suite(
    label: str,
    events: pd.DataFrame,
    day_idx: Dict[Tuple[str, str], dict],
    mode: str,
    slip: float,
) -> dict:
    # 每檔每日最多取 1 筆（無重疊、最貼近實盤）
    seen = set()
    grosses, nets, dlist = [], [], []
    syms = events["symbol"].to_numpy()
    dates = events["date"].to_numpy()
    pos_arr = events["_pos_in_day"].to_numpy()
    side_arr = events["_trade_side"].to_numpy()
    for sym, dt, pos_i, side_v in zip(syms, dates, pos_arr, side_arr):
        k = (sym, dt)
        if k in seen:
            continue
        day = day_idx.get(k)
        if day is None:
            continue
        res = sim_dynamic_exit(day, int(pos_i), int(side_v), mode, slip)
        if res is None:
            continue
        seen.add(k)
        grosses.append(res[0])
        nets.append(res[1])
        dlist.append(dt)
    if not nets:
        return {"mode": mode, "n": 0}
    ga = np.array(grosses)
    na = np.array(nets)
    da = np.array(dlist)
    mu_d, td = base.daily_t(da, na)
    df_d = pd.DataFrame({"d": da, "v": na}).groupby("d")["v"].mean()
    ex_best = float(df_d.drop(index=df_d.idxmax()).mean()) if len(df_d) > 1 else 0.0
    return {
        "label": label, "mode": mode, "slip": slip,
        "n": len(na), "days": len(df_d),
        "wr": float(np.mean(na > 0) * 100.0),
        "gross": float(np.mean(ga)),
        "net": float(np.mean(na)),
        "day_mean": mu_d,
        "t_daily": td,
        "ex_best": ex_best,
        "best_day": str(df_d.idxmax()),
        "best_val": float(df_d.max()),
    }


def main() -> int:
    panel = base.load_1m()
    df = base.build_features(panel)
    df = add_ext_horizons(df)
    df["_pos_in_day"] = df.groupby(["symbol", "date"], sort=False).cumcount()

    # 僅保留 09:05 ~ 12:20（確保 +60m 在連續盤內）
    elig = df[
        (df["min_idx"] >= 5)
        & (df["min_idx"] <= 200)
        & (df["bar_dir"] != 0)
        & (df["entry_open"] > 0)
        & (df["fade_60m"].notna())
    ].copy()

    sp5 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 5)], COOLDOWN)
    sp3 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 3)], COOLDOWN)
    print(f"\n樣本數（09:05~12:20）：基準={len(elig):,}｜前5分≥3x={len(sp3):,}｜前5分≥5x={len(sp5):,}")

    # ── 一、延伸持有期純爆量統計 ──
    print("\n" + "=" * 122)
    print(f"【一、延伸持有期純爆量統計（前5分均量≥5x, curr_vol≥50）｜來回稅費 {RT_COST_PCT:.3f}%】")
    print("=" * 122)
    print(f"  {'週期':<6} {'平均|波動|':>9} | {'基準毛反轉':>10} | {'爆量毛反轉':>10} {'反轉率':>7} {'反向淨0滑':>10} {'反向t':>7} | {'順勢毛':>9} {'順勢淨0滑':>10} {'順勢t':>7}")
    for h_lbl, col, acol in [(f"{h}m", f"fade_{h}m", f"abs_{h}m") for h in EXT_HORIZONS] + [("EOD", "fade_eod", "abs_eod")]:
        ab = float(sp5[acol].mean())
        bm = float(elig[col].mean())
        sm = float(sp5[col].mean())
        wr = float((sp5[col] > 0).mean() * 100.0)
        fnet = sm - RT_COST_PCT
        _, ft = base.daily_t(sp5["date"].to_numpy(), sp5[col].to_numpy() - RT_COST_PCT)
        cnet = -sm - RT_COST_PCT
        _, ct = base.daily_t(sp5["date"].to_numpy(), -sp5[col].to_numpy() - RT_COST_PCT)
        print(
            f"  +{h_lbl:<5} {ab:>8.3f}% | {bm:>+9.4f}% | "
            f"{sm:>+9.4f}% {wr:>6.1f}% {fnet:>+9.4f}% {ft:>+7.2f} | "
            f"{-sm:>+8.4f}% {cnet:>+9.4f}% {ct:>+7.2f}"
        )

    # ── 二、時間切分 & 訓練模型（LGB-Reg / Ridge）──
    dates = sorted(elig["date"].unique())
    tr_end = dates[int(len(dates) * 0.60)]
    va_end = dates[int(len(dates) * 0.80)]
    print("\n" + "=" * 122)
    print(f"【二、延伸持有期 ML 建模（前5分均量≥3x, {len(sp3):,} 筆）】")
    print(f"嚴格時間切分：Train <= {tr_end} | Val {tr_end} < d <= {va_end} | Test > {va_end}（完全盲測）")
    print("=" * 122)

    X_raw = sp3[base.FEAT_COLS].to_numpy(dtype=np.float32)
    X_raw = np.where(np.isfinite(X_raw), X_raw, np.nan)
    d_arr = sp3["date"].to_numpy()
    m_tr = d_arr <= tr_end
    m_va = (d_arr > tr_end) & (d_arr <= va_end)
    m_te = d_arr > va_end
    med = np.nanmedian(X_raw[m_tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isnan(X_raw), med, X_raw)
    sc = StandardScaler()
    X_sc_tr = sc.fit_transform(X_imp[m_tr])
    X_sc_va = sc.transform(X_imp[m_va])
    X_sc_te = sc.transform(X_imp[m_te])

    saved_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for h_lbl, col in [(f"{h}m", f"fade_{h}m") for h in EXT_HORIZONS] + [("EOD", "fade_eod")]:
        y_ret = sp3[col].to_numpy(dtype=np.float64)
        y_tr, y_va, y_te = y_ret[m_tr], y_ret[m_va], y_ret[m_te]
        dt_te = d_arr[m_te]

        rg = Ridge(alpha=2000.0).fit(X_sc_tr, y_tr)
        p_rg_va, p_rg_te = rg.predict(X_sc_va), rg.predict(X_sc_te)

        reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        reg.fit(X_raw[m_tr], y_tr, eval_set=[(X_raw[m_va], y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
        p_lg_va, p_lg_te = reg.predict(X_raw[m_va]), reg.predict(X_raw[m_te])
        saved_preds[h_lbl] = (p_lg_va, p_lg_te)

        print(f"\n  --- +{h_lbl}（Test n={len(y_te):,}｜全反向毛均={y_te.mean():+.4f}%）---")
        for mn, pv, pt in (("Ridge", p_rg_va, p_rg_te), ("LGB-Reg", p_lg_va, p_lg_te)):
            qh, ql = float(np.quantile(pv, 0.95)), float(np.quantile(pv, 0.05))
            mf, mc = pt >= qh, pt <= ql
            fg = float(np.mean(y_te[mf])) if mf.sum() >= 20 else float("nan")
            cg = float(np.mean(-y_te[mc])) if mc.sum() >= 20 else float("nan")
            _, ft = base.daily_t(dt_te[mf], y_te[mf] - RT_COST_PCT) if mf.sum() >= 20 else (0, 0)
            _, ct = base.daily_t(dt_te[mc], -y_te[mc] - RT_COST_PCT) if mc.sum() >= 20 else (0, 0)
            print(
                f"    {mn:<8} | Top5%反向(n={int(mf.sum()):>4}): 毛{fg:>+.4f}% 淨0滑{fg-RT_COST_PCT:>+.4f}%(t={ft:>+.2f}) | "
                f"Bot5%順勢(n={int(mc.sum()):>4}): 毛{cg:>+.4f}% 淨0滑{cg-RT_COST_PCT:>+.4f}%(t={ct:>+.2f})"
            )

    # ── 三、訓練「持倉中每 1 分鐘動態出場模型」（預測未來 5m 絕對做多毛報酬，只 fit Train）──
    print("\n訓練持倉動態出場模型（LGB 預測所有 1m K 棒未來 5m 順向毛報酬，僅 fit Train）...")
    t_m = time.time()
    # 用所有連續盤非爆量+爆量 1m K 棒（不含 Val/Test）隨機抽 25 萬筆訓練
    d_all = df["date"].to_numpy()
    ok_dyn_tr = (d_all <= tr_end) & (df["min_idx"] >= 5) & (df["min_idx"] <= 255) & df["fwd_long_5m"].notna().to_numpy()
    rng = np.random.default_rng(42)
    tr_dyn_idx = np.flatnonzero(ok_dyn_tr)
    if len(tr_dyn_idx) > 250_000:
        tr_dyn_idx = np.sort(rng.choice(tr_dyn_idx, size=250_000, replace=False))
    # 對齊方向無關的特徵：使用 raw（不做 bar_dir 翻轉的 1m 絕對做多視角）
    df["_m50_1m"] = df["m50_ret_1m"]
    df["_m50_5m"] = df["m50_ret_5m"]
    df["_m50_10m"] = df["m50_ret_10m"]
    g_all = df.groupby(["symbol", "date"], sort=False)
    df["_r1"] = (df["close"] / (g_all["close"].shift(1) + 1e-9) - 1.0) * 100.0
    df["_r5"] = (df["close"] / (g_all["close"].shift(5) + 1e-9) - 1.0) * 100.0
    df["_r15"] = (df["close"] / (g_all["close"].shift(15) + 1e-9) - 1.0) * 100.0
    df["_vw_dist"] = np.where(df["bar_dir"] == 0, np.nan, df["bar_dir"] * df["signed_vwap_dist"])
    df["_pos_raw"] = np.where(df["bar_dir"] == 1, df["signed_pos_day"], 1.0 - df["signed_pos_day"])
    dyn_feats = ["min_idx", "_r1", "_r5", "_r15", "_m50_1m", "_m50_5m", "_m50_10m", "_vw_dist", "_pos_raw", "atr_10m_pct", "log_r_ma5", "price_log"]
    Xd_all = df[dyn_feats].to_numpy(dtype=np.float32)
    Xd_all = np.where(np.isfinite(Xd_all), Xd_all, np.nan)
    ok_dyn_va = (d_all > tr_end) & (d_all <= va_end) & (df["min_idx"] >= 5) & (df["min_idx"] <= 255) & df["fwd_long_5m"].notna().to_numpy()
    va_dyn_idx = np.flatnonzero(ok_dyn_va)
    if len(va_dyn_idx) > 80_000:
        va_dyn_idx = np.sort(rng.choice(va_dyn_idx, size=80_000, replace=False))
    dyn_model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
        min_child_samples=500, subsample=0.7, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    dyn_model.fit(
        Xd_all[tr_dyn_idx], df["fwd_long_5m"].to_numpy()[tr_dyn_idx],
        eval_set=[(Xd_all[va_dyn_idx], df["fwd_long_5m"].to_numpy()[va_dyn_idx])],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    # 僅在 Test 日期預測，加快速度
    pred_long_5m = np.zeros(len(df), dtype=np.float32)
    te_all_idx = np.flatnonzero(d_all > va_end)
    pred_long_5m[te_all_idx] = dyn_model.predict(Xd_all[te_all_idx]).astype(np.float32)
    df["_pred_long_5m"] = pred_long_5m
    day_idx = build_day_index(df[df["date"] > va_end])
    print(f"動態出場模型完成（{time.time()-t_m:.1f}s）")

    # ── 四、逐根 1m 比較 6 種出場方式（完全盲測 Test，每檔每日限 1 筆）──
    modes = [
        ("Fixed 30m", "fixed_30m"),
        ("Fixed EOD", "fixed_eod"),
        ("Trail 0.30%", "trail_03"),
        ("Trail 0.50%", "trail_05"),
        ("BE+0.25%→Tr0.3%", "be_trail"),
        ("Model-Exit(5m)", "model_exit"),
    ]
    sp3_te = sp3.loc[m_te].copy().reset_index(drop=True)
    results = []

    print("\n" + "=" * 122)
    print("【三、固定進場訊號 × 6 種出場規則頭對頭比較（Test 盲測，每檔每日限 1 筆，無重疊）】")
    print("=" * 122)
    for src_h in ("30m", "EOD"):
        p_va, p_te = saved_preds[src_h]
        qh, ql = float(np.quantile(p_va, 0.95)), float(np.quantile(p_va, 0.05))
        # (a) 順勢組 Bot5%：交易方向 = bar_dir
        ev_cont = sp3_te.loc[p_te <= ql].copy()
        ev_cont["_trade_side"] = ev_cont["bar_dir"].astype(np.int32)
        # (b) 反向組 Top5%：交易方向 = -bar_dir
        ev_fade = sp3_te.loc[p_te >= qh].copy()
        ev_fade["_trade_side"] = (-ev_fade["bar_dir"]).astype(np.int32)
        for group_lbl, ev_df in ((f"LGB({src_h}) Bot5% 順勢", ev_cont), (f"LGB({src_h}) Top5% 反向", ev_fade)):
            for slip in (0.0, 0.5):
                print(f"\n  [{group_lbl}｜slip={slip} 檔｜原始候選={len(ev_df)} 筆]")
                print(f"    {'出場方式':<18} {'筆數':>4} {'天':>3} {'勝率':>6} {'毛均%':>9} {'淨均%':>9} {'日均%':>9} {'日t':>7} {'去最賺日%':>10}")
                for mlbl, mcode in modes:
                    r = eval_exit_suite(f"{group_lbl}|{slip}", ev_df, day_idx, mcode, slip)
                    if r["n"] == 0:
                        continue
                    print(
                        f"    {mlbl:<18} {r['n']:>4} {r['days']:>3} {r['wr']:>5.1f}% "
                        f"{r['gross']:>+8.4f}% {r['net']:>+8.4f}% {r['day_mean']:>+8.4f}% {r['t_daily']:>+7.2f} {r['ex_best']:>+9.4f}%"
                    )
                    results.append(r)

    out_csv = HERE / "etf_ext_horizon_dyn_exit_20261231.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 明細已寫入：{out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
40 檔一般型 ETF：以『主程式現有的停損／停利規則』套用在 1m 爆量與 ML 進場訊號上
(etf_main_exits_on_vol_ml_20261231.py)
================================================================================
直接測試主程式（strategy_core.py / fubon_vwap_monitor.py）的各類出場方式：
  1. 固定 +1.0% 停利 / -1.8% 硬停損（舊版「停利預估價 101%」）
  2. 固定 +2.5% 停利 / -1.8% 硬停損（legacy TP/SL，不看 VWAP 與 ±2σ）
  3. 固定 +1.0% 停利 / -0.5% 緊停損
  4. ±2σ 通道停利（毛利 ≥ 0.60%）/ -1.8% 硬停損（不看 VWAP）
  5. 只看 VWAP 停損訊號（5m 收盤跌破/站回均價線）+ 抱收盤
  6. 只看爆量長影線警戒（5m 量比 ≥ 1.8x 且影線 > max(實體×1.5, 股價×0.4%)）+ 抱收盤
  7. 主程式完整 legacy（+2.5% / ±2σ(≥0.6%) / -1.8% / 5m 收破 VWAP）
  8. 主程式完整 legacy + 5m 爆量長影線警戒
  9. 純抱到 13:30 收盤集合競價（對照基準）
  10. 只設 -1.8% 硬停損 + 抱收盤（不設停利）

套用的 4 組進場訊號（Test > 2026-11-18 完全盲測，每檔每日限 1 筆無重疊）：
  - (A) LGB-Reg(30m) Bot5% 順勢（跟隨 0050 領先落後／動能）
  - (B) LGB-Reg(30m) Top5% 反向（賭短線反轉）
  - (C) LGB-Reg(5m)  Bot5% 順勢
  - (D) 純爆量規則：前5分均量 ≥ 5x、curr_vol ≥ 50 張（順勢 vs 反向）

嚴格因果、官方 ETF 檔位（<50: 0.01, >=50: 0.05）、ETF 稅 0.10%、3 折手續費、
限價停利穿價 1 檔、日群聚 t 值、拔除最賺單日。純本機讀取 data/1m/*.csv，無下單。
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import etf_short_horizon_vol_ml_20261231 as base

RT_COST_PCT = base.RT_COST_PCT
COOLDOWN = 5


def add_vwap_and_5m_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    對 1m 面板逐根計算：
      - 累計 VWAP、sigma(含 0.3% 下限)、upper_2、lower_2（完全比照 strategy_core.py）
      - 5 分 K 收定時點（mm % 5 == 4，即 09:04, 09:09, ...）之 5m vol_ratio（比前 3 根 5m 均量）
        與長上影／長下影警戒旗標（完全比照 strategy_core.py）。
    """
    g = df.groupby(["symbol", "date"], sort=False)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["_pv"] = tp * df["volume"]
    df["_pv2"] = (tp ** 2) * df["volume"]
    cv = g["volume"].cumsum()
    cpv = df.groupby(["symbol", "date"], sort=False)["_pv"].cumsum()
    cpv2 = df.groupby(["symbol", "date"], sort=False)["_pv2"].cumsum()
    sv = np.where(cv > 0, cv, np.nan)
    vwap = np.where(cv > 0, cpv / sv, df["close"])
    var = np.maximum(0.0, np.where(cv > 0, cpv2 / sv - vwap ** 2, 0.0))
    sigma = np.maximum(np.sqrt(var), vwap * 0.003)
    df["vwap"] = vwap
    df["upper_2"] = vwap + 2.0 * sigma
    df["lower_2"] = vwap - 2.0 * sigma
    df = df.drop(columns=["_pv", "_pv2"])

    # 建立 5 分 K 聚合表，只在每根 5 分 K 收定那 1 分鐘（該 bucket 最後一筆 1m）標記旗標
    df["_b5"] = df["min_idx"] // 5
    df["_row_pos"] = np.arange(len(df))
    b5 = df.groupby(["symbol", "date", "_b5"], sort=False).agg(
        o5=("open", "first"),
        h5=("high", "max"),
        l5=("low", "min"),
        c5=("close", "last"),
        v5=("volume", "sum"),
        vw5=("vwap", "last"),
        u2_5=("upper_2", "last"),
        l2_5=("lower_2", "last"),
        last_pos=("_row_pos", "last"),
    ).reset_index()
    gb = b5.groupby(["symbol", "date"], sort=False)
    b5["avg3_v"] = gb["v5"].transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    b5["vr5"] = np.where(b5["avg3_v"] > 0, b5["v5"] / b5["avg3_v"], 1.0)
    body = np.abs(b5["c5"] - b5["o5"])
    up_sh = b5["h5"] - np.maximum(b5["o5"], b5["c5"])
    dn_sh = np.minimum(b5["o5"], b5["c5"]) - b5["l5"]
    b5["warn_up"] = (b5["c5"] > b5["vw5"]) & (b5["vr5"] >= 1.8) & (up_sh > np.maximum(body * 1.5, b5["c5"] * 0.004))
    b5["warn_dn"] = (b5["c5"] < b5["vw5"]) & (b5["vr5"] >= 1.8) & (dn_sh > np.maximum(body * 1.5, b5["c5"] * 0.004))

    is_5m_close = np.zeros(len(df), dtype=bool)
    warn_up = np.zeros(len(df), dtype=bool)
    warn_dn = np.zeros(len(df), dtype=bool)
    pos_arr = b5["last_pos"].to_numpy()
    is_5m_close[pos_arr] = True
    warn_up[pos_arr] = b5["warn_up"].to_numpy()
    warn_dn[pos_arr] = b5["warn_dn"].to_numpy()
    df["is_5m_close"] = is_5m_close
    df["warn_up_5m"] = warn_up
    df["warn_dn_5m"] = warn_dn
    df = df.drop(columns=["_b5", "_row_pos"])
    return df


def build_day_index(df: pd.DataFrame) -> Dict[Tuple[str, str], dict]:
    out: Dict[Tuple[str, str], dict] = {}
    syms = df["symbol"].to_numpy()
    dates = df["date"].to_numpy()
    arrs = {
        "o": df["open"].to_numpy(dtype=np.float64),
        "h": df["high"].to_numpy(dtype=np.float64),
        "l": df["low"].to_numpy(dtype=np.float64),
        "c": df["close"].to_numpy(dtype=np.float64),
        "vw": df["vwap"].to_numpy(dtype=np.float64),
        "u2": df["upper_2"].to_numpy(dtype=np.float64),
        "l2": df["lower_2"].to_numpy(dtype=np.float64),
        "c5": df["is_5m_close"].to_numpy(dtype=bool),
        "wu": df["warn_up_5m"].to_numpy(dtype=bool),
        "wd": df["warn_dn_5m"].to_numpy(dtype=bool),
    }
    n = len(df)
    changed = np.empty(n, dtype=bool)
    changed[0] = True
    changed[1:] = (syms[1:] != syms[:-1]) | (dates[1:] != dates[:-1])
    bounds = np.flatnonzero(changed)
    ends = np.append(bounds[1:], n)
    for s_i, e_i in zip(bounds, ends):
        out[(syms[s_i], dates[s_i])] = {k: v[s_i:e_i] for k, v in arrs.items()}
    return out


def sim_main_exit(
    day: dict,
    sig_idx: int,
    side: int,          # +1 LONG, -1 SHORT
    cfg: dict,
    slip_ticks: float,
) -> Optional[Tuple[float, float, str]]:
    """
    嚴格因果 1m 模擬主程式各出場規則：
      - sig_idx 收盤決定 → sig_idx+1 開盤成交（計入 slip_ticks 不利滑價）
      - 固定停利 tp_pct：限價穿價 1 檔（不計出場滑價）
      - 硬停損 sl_pct：盤中觸及市價出場（計入 slip_ticks）
      - 同根同時碰到 TP 與 SL：保守先停損
      - ±2σ 通道停利（use_band_tp）：5m 收定判斷觸及 ±2σ 且毛利 ≥ 0.60% → 下一根開盤出場
      - VWAP 停損（use_vwap_sl）：5m 收定判斷跌破／站回 VWAP（沿用 strategy_core.py 進場在逆側防呆）→ 下一根開盤出場
      - 爆量長影線警戒（use_warn）：5m 收定觸發反向長影線警戒 → 下一根開盤出場
      - 未出場者抱到最後一根（13:30 集合競價，0 出場滑價）
    """
    o, h, l, c = day["o"], day["h"], day["l"], day["c"]
    vw, u2, l2 = day["vw"], day["u2"], day["l2"]
    is_c5, wu, wd = day["c5"], day["wu"], day["wd"]
    n = len(o)
    ei = sig_idx + 1
    if ei >= n - 1 or o[ei] <= 0:
        return None
    t_in = 0.01 if o[ei] < 50.0 else 0.05
    ep = o[ei] + side * slip_ticks * t_in

    tp_pct = cfg.get("tp_pct")
    sl_pct = cfg.get("sl_pct")
    use_band = cfg.get("use_band_tp", False)
    use_vwap = cfg.get("use_vwap_sl", False)
    use_warn = cfg.get("use_warn", False)

    tp_px = (ep * (1.0 + side * tp_pct / 100.0)) if tp_pct is not None else None
    sl_px = (ep * (1.0 - side * sl_pct / 100.0)) if sl_pct is not None else None
    tp_buf = (0.01 if tp_px < 50.0 else 0.05) if tp_px is not None else 0.0

    pending_reason: Optional[str] = None
    exit_px = c[-1]
    reason = "EOD"

    for j in range(ei, n):
        # (a) 執行上一根 5m 收定觸發的市價出場
        if pending_reason is not None:
            tj = 0.01 if o[j] < 50.0 else 0.05
            exit_px = o[j] - side * slip_ticks * tj
            reason = pending_reason
            break

        # (b) 盤中硬停損／固定停利（同根雙觸先停損）
        gapped = j > ei
        hit_sl = False
        if sl_px is not None:
            hit_sl = (l[j] <= sl_px) if side == 1 else (h[j] >= sl_px)
        hit_tp = False
        if tp_px is not None:
            hit_tp = (h[j] >= tp_px + tp_buf - 1e-9) if side == 1 else (l[j] <= tp_px - tp_buf + 1e-9)

        if hit_sl:
            raw_x = (min(sl_px, o[j]) if gapped else sl_px) if side == 1 else (max(sl_px, o[j]) if gapped else sl_px)
            tj = 0.01 if raw_x < 50.0 else 0.05
            exit_px = raw_x - side * slip_ticks * tj
            reason = "SL"
            break
        if hit_tp:
            exit_px = (max(tp_px, o[j]) if gapped else tp_px) if side == 1 else (min(tp_px, o[j]) if gapped else tp_px)
            reason = "TP"
            break

        # (c) 尾盤集合競價（13:30，不計價差滑價）
        if j == n - 1:
            exit_px = c[j]
            reason = "EOD"
            break

        # (d) 5m 收定判斷主程式通道停利／VWAP停損／爆量長影線警戒
        if is_c5[j]:
            pnl_pct = side * (c[j] / ep - 1.0) * 100.0
            if use_band:
                if side == 1 and u2[j] > 0 and (h[j] >= u2[j] or c[j] >= u2[j]) and pnl_pct >= 0.60:
                    pending_reason = "BAND_TP"
                    continue
                if side == -1 and l2[j] > 0 and (l[j] <= l2[j] or c[j] <= l2[j]) and pnl_pct >= 0.60:
                    pending_reason = "BAND_TP"
                    continue
            if use_vwap and vw[j] > 0:
                if side == 1 and c[j] < vw[j] and (ep >= vw[j] or c[j] < ep):
                    pending_reason = "VWAP_SL"
                    continue
                if side == -1 and c[j] > vw[j] and (ep <= vw[j] or c[j] > ep):
                    pending_reason = "VWAP_SL"
                    continue
            if use_warn:
                if side == 1 and wu[j]:
                    pending_reason = "WARN"
                    continue
                if side == -1 and wd[j]:
                    pending_reason = "WARN"
                    continue

    gross = side * (exit_px / ep - 1.0) * 100.0
    net = gross - RT_COST_PCT
    return gross, net, reason


EXIT_RULES: List[Tuple[str, dict]] = [
    ("固定TP1.0% / SL1.8%", {"tp_pct": 1.0, "sl_pct": 1.8}),
    ("固定TP2.5% / SL1.8%", {"tp_pct": 2.5, "sl_pct": 1.8}),
    ("固定TP1.0% / SL0.5%", {"tp_pct": 1.0, "sl_pct": 0.5}),
    ("±2σ停利 / SL1.8%", {"sl_pct": 1.8, "use_band_tp": True}),
    ("只看VWAP停損+抱EOD", {"use_vwap_sl": True}),
    ("只看長影線警戒+抱EOD", {"use_warn": True}),
    ("只設SL1.8%+抱EOD", {"sl_pct": 1.8}),
    ("完整legacy(TP2.5/2σ/SL1.8/VWAP)", {"tp_pct": 2.5, "sl_pct": 1.8, "use_band_tp": True, "use_vwap_sl": True}),
    ("完整legacy+長影線警戒", {"tp_pct": 2.5, "sl_pct": 1.8, "use_band_tp": True, "use_vwap_sl": True, "use_warn": True}),
    ("純抱到13:30(無TP/SL)", {}),
]


def eval_group(events: pd.DataFrame, day_idx: Dict[Tuple[str, str], dict], cfg: dict, slip: float) -> dict:
    seen = set()
    grosses, nets, dlist = [], [], []
    reasons: Dict[str, int] = {}
    syms = events["symbol"].to_numpy()
    dates = events["date"].to_numpy()
    pos_arr = events["_pos_in_day"].to_numpy()
    side_arr = events["_trade_side"].to_numpy()
    for sym, dt, pi, sv in zip(syms, dates, pos_arr, side_arr):
        k = (sym, dt)
        if k in seen:
            continue
        day = day_idx.get(k)
        if day is None:
            continue
        res = sim_main_exit(day, int(pi), int(sv), cfg, slip)
        if res is None:
            continue
        seen.add(k)
        grosses.append(res[0])
        nets.append(res[1])
        dlist.append(dt)
        reasons[res[2]] = reasons.get(res[2], 0) + 1
    if not nets:
        return {"n": 0}
    ga = np.array(grosses)
    na = np.array(nets)
    da = np.array(dlist)
    mu_d, td = base.daily_t(da, na)
    dfd = pd.DataFrame({"d": da, "v": na}).groupby("d")["v"].mean()
    ex_best = float(dfd.drop(index=dfd.idxmax()).mean()) if len(dfd) > 1 else 0.0
    return {
        "n": len(na), "days": len(dfd), "wr": float(np.mean(na > 0) * 100.0),
        "gross": float(np.mean(ga)), "net": float(np.mean(na)),
        "day_mean": mu_d, "t_daily": td, "ex_best": ex_best,
        "top_reason": max(reasons.items(), key=lambda x: x[1])[0],
    }


def main() -> int:
    panel = base.load_1m()
    # 保留連續盤 + 13:30 集合競價作為 EOD（load_1m 只取 09:00~13:24，足夠代表收盤）
    df = base.build_features(panel)
    df = add_vwap_and_5m_flags(df)
    df["_pos_in_day"] = df.groupby(["symbol", "date"], sort=False).cumcount()

    # 計算 LGB 訓練目標（+5m 與 +30m 毛反轉%）
    g = df.groupby(["symbol", "date"], sort=False)
    ep = df["entry_open"].to_numpy()
    d = df["bar_dir"].to_numpy()
    df["fade_30m"] = -((g["close"].shift(-30).to_numpy() / (ep + 1e-9) - 1.0) * 100.0) * d
    elig = df[
        (df["min_idx"] >= 5)
        & (df["min_idx"] <= 220)   # 最晚 12:40 進場（與主程式開倉時段接近）
        & (df["bar_dir"] != 0)
        & (df["entry_open"] > 0)
        & (df["fade_30m"].notna())
    ].copy()
    sp3 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 3)], COOLDOWN)
    sp5 = base.apply_cooldown(elig[(elig["volume"] >= 50) & (elig["ratio_ma5"] >= 5)], COOLDOWN)

    dates = sorted(elig["date"].unique())
    tr_end = dates[int(len(dates) * 0.60)]
    va_end = dates[int(len(dates) * 0.80)]
    print(f"切分：Train <= {tr_end} | Val {tr_end} < d <= {va_end} | Test > {va_end}（完全盲測）")

    X_raw = np.where(np.isfinite(sp3[base.FEAT_COLS].to_numpy(dtype=np.float32)),
                     sp3[base.FEAT_COLS].to_numpy(dtype=np.float32), np.nan)
    d_arr = sp3["date"].to_numpy()
    m_tr, m_va, m_te = d_arr <= tr_end, (d_arr > tr_end) & (d_arr <= va_end), d_arr > va_end

    def fit_lgb(col: str):
        y = sp3[col].to_numpy(dtype=np.float64)
        reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        reg.fit(X_raw[m_tr], y[m_tr], eval_set=[(X_raw[m_va], y[m_va])],
                callbacks=[lgb.early_stopping(30, verbose=False)])
        return reg.predict(X_raw[m_va]), reg.predict(X_raw[m_te])

    pva_30, pte_30 = fit_lgb("fade_30m")
    pva_5, pte_5 = fit_lgb("fade_5m")

    sp3_te = sp3.loc[m_te].copy().reset_index(drop=True)
    sp5_te = sp5.loc[sp5["date"] > va_end].copy().reset_index(drop=True)
    day_idx = build_day_index(df[df["date"] > va_end])

    # 組裝 5 組進場訊號
    groups: List[Tuple[str, pd.DataFrame]] = []
    for name, pv, pt, want_cont in [
        ("LGB(30m) Bot5% 順勢", pva_30, pte_30, True),
        ("LGB(30m) Top5% 反向", pva_30, pte_30, False),
        ("LGB(5m) Bot5% 順勢", pva_5, pte_5, True),
    ]:
        thr = float(np.quantile(pv, 0.05 if want_cont else 0.95))
        msk = (pt <= thr) if want_cont else (pt >= thr)
        ev = sp3_te.loc[msk].copy()
        ev["_trade_side"] = (ev["bar_dir"] if want_cont else -ev["bar_dir"]).astype(np.int32)
        groups.append((name, ev))

    ev_p5_c = sp5_te.copy(); ev_p5_c["_trade_side"] = ev_p5_c["bar_dir"].astype(np.int32)
    ev_p5_f = sp5_te.copy(); ev_p5_f["_trade_side"] = (-ev_p5_f["bar_dir"]).astype(np.int32)
    groups.append(("純爆量(≥5x) 順勢", ev_p5_c))
    groups.append(("純爆量(≥5x) 反向", ev_p5_f))

    all_rows = []
    for slip in (0.0, 0.5):
        print("\n" + "=" * 124)
        print(f"【主程式出場規則 × 1m 爆量/ML 進場｜Test 盲測｜slip={slip} 檔｜日限 1 筆無重疊｜ETF 稅 0.10% + 3折手續費】")
        print("=" * 124)
        for gname, ev_df in groups:
            print(f"\n  [{gname}｜候選={len(ev_df)} 筆]")
            print(f"    {'出場規則':<32} {'筆':>4} {'天':>3} {'勝率':>6} {'毛均%':>8} {'筆均淨%':>9} {'日均淨%':>9} {'日t':>7} {'去最賺日%':>10} {'主出場':<8}")
            for elbl, ecfg in EXIT_RULES:
                r = eval_group(ev_df, day_idx, ecfg, slip)
                if r["n"] == 0:
                    continue
                print(
                    f"    {elbl:<32} {r['n']:>4} {r['days']:>3} {r['wr']:>5.1f}% "
                    f"{r['gross']:>+7.3f}% {r['net']:>+8.3f}% {r['day_mean']:>+8.3f}% "
                    f"{r['t_daily']:>+7.2f} {r['ex_best']:>+9.3f}% {r['top_reason']:<8}"
                )
                all_rows.append({"slip": slip, "entry": gname, "exit": elbl, **r})

    out_csv = HERE / "etf_main_exits_on_vol_ml_20261231.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[完成] 明細已寫入：{out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

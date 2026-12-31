#!/usr/bin/env python3
"""
40 檔一般型 ETF 1 分 K「爆量轉折」事件研究 (etf_vol_spike_1m_20261231.py)
==========================================================================
檢驗兩個關鍵問題：
  1. 正向檢驗（實戰能不能賺）：當 1 分 K 出現「比前 1 分鐘（或前 5 分鐘均量）高 3x / 5x / 8x / 10x」時，
     從下一根（i+1）開盤進場，未來 5 / 15 / 30 分鐘與尾盤（13:30）究竟是「反轉」還是「延續」？
     扣除 ETF 證交稅 0.10% + 3 折手續費（約 0.185%）與滑價後，反向做（賭轉折）期望值是否為正？
  2. 反向檢驗（為何肉眼看圖覺得很準）：把盤中真正的「顯著反轉點」找出來，算「召回率 vs 精確率」
     （轉折點旁邊多常爆量 vs 爆量之後多常真的轉折），量化確認偏誤（base-rate illusion）。

純讀取本機 data/1m/*.csv，無網路、無下單。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_1M = REPO_ROOT / "data" / "1m"
NOTIONAL = 190_000.0
RT_COST_PCT = (0.001425 * 0.30 * 2 + 0.0010) * 100.0  # 約 0.1855%（無低消近似，另算精確整張）
COOLDOWN_BARS = 15


def etf_tick(p: np.ndarray) -> np.ndarray:
    return np.where(p < 50.0, 0.01, 0.05)


def load_1m_panel() -> pd.DataFrame:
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
        df = df[((df["min_idx"] >= 0) & (df["min_idx"] <= 264)) | (df["time"] == "13:30")].copy()
        df = df.sort_values(["date", "time"]).drop_duplicates(["date", "time"]).reset_index(drop=True)
        df["symbol"] = sym
        parts.append(df[["symbol", "date", "time", "min_idx", "open", "high", "low", "close", "volume"]])
    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["symbol", "date", "time"]).reset_index(drop=True)


def build_events(panel: pd.DataFrame) -> pd.DataFrame:
    """向量化建立每個 (symbol, date, bar) 的爆量比、位置、影線、與未來報酬。"""
    g = panel.groupby(["symbol", "date"], sort=False)
    panel["prev_vol"] = g["volume"].shift(1)
    panel["ma5_vol"] = g["volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    panel["ratio_prev1"] = np.where(panel["prev_vol"] >= 10, panel["volume"] / panel["prev_vol"], np.nan)
    panel["ratio_ma5"] = np.where(panel["ma5_vol"] >= 10, panel["volume"] / panel["ma5_vol"], np.nan)

    # 截至當根之日內高低位置（嚴格因果）
    dhi = g["high"].cummax()
    dlo = g["low"].cummin()
    panel["pos_day"] = (panel["close"] - dlo) / (dhi - dlo + 1e-9)

    # 方向與影線
    panel["bar_dir"] = np.sign(panel["close"] - panel["open"])  # +1 紅 / -1 黑 / 0 十字
    span = panel["high"] - panel["low"] + 1e-9
    panel["up_wick"] = (panel["high"] - np.maximum(panel["open"], panel["close"])) / span
    panel["dn_wick"] = (np.minimum(panel["open"], panel["close"]) - panel["low"]) / span
    panel["bar_ret"] = (panel["close"] / (panel["open"] + 1e-9) - 1.0) * 100.0
    panel["prev_10m_ret"] = (panel["close"] / (g["close"].shift(10) + 1e-9) - 1.0) * 100.0

    # 未來進場與出場價格（嚴格 i+1 開盤進場）
    panel["entry_open"] = g["open"].shift(-1)
    panel["px_5m"] = g["close"].shift(-6)     # i+1 開盤進 → i+6 收盤（約 5 分鐘後）
    panel["px_15m"] = g["close"].shift(-16)   # 約 15 分鐘後
    panel["px_30m"] = g["close"].shift(-31)   # 約 30 分鐘後
    panel["px_eod"] = g["close"].transform("last")
    # 未來 30m 的最高／最低（供反向檢驗「是不是明顯轉折點」用）
    # 以 i+1..i+30 的收盤或高低計算
    panel["fwd_hi_15"] = g["high"].transform(lambda s: s[::-1].rolling(15, min_periods=15).max()[::-1].shift(-1))
    panel["fwd_lo_15"] = g["low"].transform(lambda s: s[::-1].rolling(15, min_periods=15).min()[::-1].shift(-1))

    # 僅保留 09:05 ~ 12:54（避開開盤與尾盤集合競價，確保 +30m 在連續盤內）
    elig = panel[
        (panel["min_idx"] >= 5)
        & (panel["min_idx"] <= 234)
        & (panel["entry_open"] > 0)
        & (panel["px_30m"] > 0)
    ].copy()

    # 計算「順原 K 棒方向」報酬（正 = 延續、負 = 反轉）
    ep = elig["entry_open"].to_numpy()
    d = elig["bar_dir"].to_numpy()
    t_tick = etf_tick(ep)
    for h, col in (("5m", "px_5m"), ("15m", "px_15m"), ("30m", "px_30m"), ("eod", "px_eod")):
        px = elig[col].to_numpy()
        raw_ret = (px / ep - 1.0) * 100.0
        elig[f"cont_{h}"] = raw_ret * d          # 正=延續，負=反轉
        elig[f"fade_{h}"] = -raw_ret * d         # 正=反轉（反向做毛報酬%）
    # 半檔滑價（進場 0.5 檔 + 出場 0.5 檔，EOD 不計出場滑價）
    elig["tick_pct"] = (t_tick / ep) * 100.0
    return elig


def apply_cooldown(df: pd.DataFrame, mask: np.ndarray, cooldown: int = COOLDOWN_BARS) -> pd.DataFrame:
    sub = df.loc[mask].copy()
    if sub.empty:
        return sub
    syms = sub["symbol"].to_numpy()
    dates = sub["date"].to_numpy()
    mins = sub["min_idx"].to_numpy()
    keep = np.zeros(len(sub), dtype=bool)
    last_key = None
    last_m = -9999
    for idx in range(len(sub)):
        k = (syms[idx], dates[idx])
        m = mins[idx]
        if k != last_key or (m - last_m) >= cooldown:
            keep[idx] = True
            last_key = k
            last_m = m
    return sub.loc[keep]


def daily_t(dates: pd.Series, vals: np.ndarray) -> Tuple[float, float]:
    tmp = pd.DataFrame({"d": dates.to_numpy(), "v": vals}).dropna()
    if tmp.empty:
        return 0.0, 0.0
    dm = tmp.groupby("d")["v"].mean().to_numpy()
    mu = float(np.mean(dm))
    if len(dm) < 2:
        return mu, 0.0
    sd = float(np.std(dm, ddof=1))
    return mu, (mu / (sd / math.sqrt(len(dm))) if sd > 0 else 0.0)


def summarize_fade(label: str, sub: pd.DataFrame, split_date: str) -> None:
    n = len(sub)
    if n < 20:
        print(f"  {label:<32} n={n:>5} (樣本不足)")
        return
    f5 = sub["fade_5m"].to_numpy()
    f15 = sub["fade_15m"].to_numpy()
    f30 = sub["fade_30m"].to_numpy()
    fe = sub["fade_eod"].to_numpy()
    rev15 = np.mean(f15 > 0) * 100.0
    rev30 = np.mean(f30 > 0) * 100.0
    # 反向做扣成本後淨報酬（slip=0.0 與 slip=0.5）
    net15_0 = f15 - RT_COST_PCT
    net30_0 = f30 - RT_COST_PCT
    net15_05 = f15 - RT_COST_PCT - sub["tick_pct"].to_numpy()      # 進 0.5 + 出 0.5 = 1 tick
    neteod_0 = fe - RT_COST_PCT
    mu15, t15 = daily_t(sub["date"], net15_0)
    mu30, t30 = daily_t(sub["date"], net30_0)
    mue, te = daily_t(sub["date"], neteod_0)
    # 前後半年穩定度（15m 毛反轉）
    h1 = sub[sub["date"] <= split_date]["fade_15m"].mean()
    h2 = sub[sub["date"] > split_date]["fade_15m"].mean()
    print(
        f"  {label:<32} n={n:>6} | 反轉率15/30={rev15:>4.1f}%/{rev30:>4.1f}% | "
        f"毛反轉5/15/30/EOD={np.mean(f5):>+.3f}/{np.mean(f15):>+.3f}/{np.mean(f30):>+.3f}/{np.mean(fe):>+.3f}% | "
        f"扣稅費(0滑)15m={np.mean(net15_0):>+.3f}%(t={t15:>+.2f}) EOD={np.mean(neteod_0):>+.3f}%(t={te:>+.2f}) | "
        f"扣稅費(0.5滑)15m={np.mean(net15_05):>+.3f}% | 前/後半15m毛={h1:>+.3f}/{h2:>+.3f}%"
    )


def main() -> int:
    print("載入 data/1m/*.csv（40 檔一般型 ETF）...")
    panel = load_1m_panel()
    print(f"原始 1m K 棒：{len(panel):,} 根｜{panel['symbol'].nunique()} 檔｜{panel['date'].nunique()} 日（{panel['date'].min()} ~ {panel['date'].max()}）")
    df = build_events(panel)
    dates = sorted(df["date"].unique())
    split_date = dates[len(dates) // 2]
    print(f"有效評估 K 棒（09:05~12:54）：{len(df):,} 根｜前後半切分：{split_date}")
    print(f"註：正向「毛反轉」代表反向做賺錢（即真的轉折）；負向代表延續原方向。來回稅費約 {RT_COST_PCT:.3f}%。\n")

    # 基準：所有有方向的 1m K 棒
    dir_ok = df["bar_dir"].to_numpy() != 0
    base = df.loc[dir_ok]
    print("=" * 150)
    print("【基準線：不看爆量，任一有方向 1m K 棒的下一根起反向報酬（毛 / 淨）】")
    print("=" * 150)
    summarize_fade("ALL non-doji bars (基準)", base, split_date)
    summarize_fade("ALL up bars (紅K後放空)", df.loc[df["bar_dir"] == 1], split_date)
    summarize_fade("ALL dn bars (黑K後做多)", df.loc[df["bar_dir"] == -1], split_date)

    # ── 一、純爆量倍數（vol >= k × 前1分 / 前5分均量，curr_vol >= 50 張，15m冷卻）──
    print("\n" + "=" * 150)
    print("【一、純爆量事件（不看位置與影線｜curr_vol ≥ 50 張｜15 分鐘冷卻）】")
    print("=" * 150)
    for col, cname in (("ratio_prev1", "前1分鐘量"), ("ratio_ma5", "前5分均量")):
        print(f"  --- 基準：{cname} ---")
        for k in (3, 5, 8, 10):
            mask = dir_ok & (df["volume"].to_numpy() >= 50) & (df[col].to_numpy() >= k)
            ev = apply_cooldown(df, mask)
            summarize_fade(f"{cname} ≥ {k}x (全部)", ev, split_date)

    # ── 二、高檔/低檔爆量 & 長上下影線爆量（最貼近肉眼所見「轉折點」）──
    print("\n" + "=" * 150)
    print("【二、細分情境：高檔/低檔爆量、紅黑K、長影線耗竭（基準：前5分均量｜curr_vol ≥ 50 張｜15m冷卻）】")
    print("=" * 150)
    v50 = df["volume"].to_numpy() >= 50
    r5 = df["ratio_ma5"].to_numpy()
    r1 = df["ratio_prev1"].to_numpy()
    d_arr = df["bar_dir"].to_numpy()
    pos = df["pos_day"].to_numpy()
    uw = df["up_wick"].to_numpy()
    dw = df["dn_wick"].to_numpy()
    br = np.abs(df["bar_ret"].to_numpy())
    p10 = df["prev_10m_ret"].to_numpy()

    cases = [
        ("前5分≥5x + 紅K (後放空)", v50 & (r5 >= 5) & (d_arr == 1)),
        ("前5分≥5x + 黑K (後做多)", v50 & (r5 >= 5) & (d_arr == -1)),
        ("高檔(≥0.85) + 紅K + ≥5x", v50 & (r5 >= 5) & (d_arr == 1) & (pos >= 0.85)),
        ("低檔(≤0.15) + 黑K + ≥5x", v50 & (r5 >= 5) & (d_arr == -1) & (pos <= 0.15)),
        ("高檔 + 急漲≥0.4% + ≥5x(紅K)", v50 & (r5 >= 5) & (d_arr == 1) & (pos >= 0.85) & (p10 >= 0.4)),
        ("低檔 + 急跌≤-0.4% + ≥5x(黑K)", v50 & (r5 >= 5) & (d_arr == -1) & (pos <= 0.15) & (p10 <= -0.4)),
        ("上影≥50% + 高檔 + ≥3x(做空)", v50 & (r5 >= 3) & (pos >= 0.80) & (uw >= 0.50) & (d_arr != 0)),
        ("下影≥50% + 低檔 + ≥3x(做多)", v50 & (r5 >= 3) & (pos <= 0.20) & (dw >= 0.50) & (d_arr != 0)),
        ("大實體(≥0.3%) + 前1分≥5x", v50 & (r1 >= 5) & (br >= 0.30) & (d_arr != 0)),
        ("大實體(≥0.3%) + 前1分≥10x", v50 & (r1 >= 10) & (br >= 0.30) & (d_arr != 0)),
        ("高價ETF(≥15元) 前5分≥5x", v50 & (r5 >= 5) & dir_ok & (df["close"].to_numpy() >= 15)),
        ("高價ETF(≥15元) 前1分≥8x", v50 & (r1 >= 8) & dir_ok & (df["close"].to_numpy() >= 15)),
    ]
    for lbl, msk in cases:
        ev = apply_cooldown(df, msk)
        # 對上影/下影個案，用實際方向計算（上影看做空、下影看做多）
        if "上影≥50%" in lbl:
            ev = ev.copy()
            ev["fade_5m"] = -(ev["px_5m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_15m"] = -(ev["px_15m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_30m"] = -(ev["px_30m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_eod"] = -(ev["px_eod"] / ev["entry_open"] - 1.0) * 100.0
        elif "下影≥50%" in lbl:
            ev = ev.copy()
            ev["fade_5m"] = (ev["px_5m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_15m"] = (ev["px_15m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_30m"] = (ev["px_30m"] / ev["entry_open"] - 1.0) * 100.0
            ev["fade_eod"] = (ev["px_eod"] / ev["entry_open"] - 1.0) * 100.0
        summarize_fade(lbl, ev, split_date)

    # ── 三、反向檢驗：量化「確認偏誤」（精確率 vs 召回率）──
    print("\n" + "=" * 150)
    print("【三、反向檢驗：為何看圖覺得爆量＝轉折？（以「未來 15m 反向走 ≥ 0.4% 且大於順向」定義顯著轉折）】")
    print("=" * 150)
    ep = df["entry_open"].to_numpy()
    d_nz = df["bar_dir"].to_numpy()
    fhi = df["fwd_hi_15"].to_numpy()
    flo = df["fwd_lo_15"].to_numpy()
    # 順向最大有利 vs 反向最大不利（以 15m 內評估是否真為轉折）
    fav_adv = np.where(
        d_nz == 1,
        (flo / ep - 1.0) * 100.0,   # 紅 K 後往下跌幅度（負值越大代表反轉越深）
        np.where(d_nz == -1, -(fhi / ep - 1.0) * 100.0, np.nan),
    )
    cont_max = np.where(
        d_nz == 1,
        (fhi / ep - 1.0) * 100.0,
        np.where(d_nz == -1, -(flo / ep - 1.0) * 100.0, np.nan),
    )
    is_turn = dir_ok & (fav_adv <= -0.40) & (np.abs(fav_adv) > np.abs(cont_max))
    base_turn = float(np.mean(is_turn[dir_ok])) * 100.0
    print(f"  全體基準：任一有方向 1m K 棒後 15 分鐘出現顯著反轉(≥0.4%)的機率 = {base_turn:.2f}%")
    for col, cname in (("ratio_prev1", "前1分"), ("ratio_ma5", "前5分均")):
        for k in (3, 5, 8, 10):
            sp = dir_ok & (df["volume"].to_numpy() >= 50) & (df[col].to_numpy() >= k)
            n_sp = int(sp.sum())
            if n_sp == 0:
                continue
            prec = float(np.mean(is_turn[sp])) * 100.0   # 爆量後真的反轉的機率
            rec = float(np.sum(is_turn & sp) / np.sum(is_turn)) * 100.0
            lift = prec / base_turn if base_turn > 0 else 0.0
            print(f"  {cname} ≥ {k:>2}x（{n_sp:>7,} 根）：爆量後真的反轉機率 = {prec:>5.2f}%（基準的 {lift:.2f}x）｜真轉折中有爆量的比例 = {rec:>5.2f}%")

    # ── 四、順勢做 vs 反向做 簡要對照（15m / 30m）──
    print("\n" + "=" * 150)
    print("【四、單看『量≥前5分均 5x & curr_vol≥50』：改用「順勢追」扣稅費(0滑)會比較好嗎？】")
    print("=" * 150)
    ev5 = apply_cooldown(df, dir_ok & (df["volume"].to_numpy() >= 50) & (df["ratio_ma5"].to_numpy() >= 5))
    for h in ("5m", "15m", "30m", "eod"):
        cn = ev5[f"cont_{h}"].to_numpy()
        fn = ev5[f"fade_{h}"].to_numpy()
        print(
            f"  +{h:<3}: 順勢毛均={np.mean(cn):>+.4f}% (扣稅費={np.mean(cn)-RT_COST_PCT:>+.4f}%) | "
            f"反向毛均={np.mean(fn):>+.4f}% (扣稅費={np.mean(fn)-RT_COST_PCT:>+.4f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

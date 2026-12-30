#!/usr/bin/env python3
"""
一般型 ETF 多週期（1m / 2m / 3m / 5m）策略搜尋 ＋ 機器學習建模驗證（嚴格因果、無未來函數）
================================================================================
- 資料來源：data/1m/*.csv（排除槓反 L/R、債券 B/D）
- 官方 ETF 升降單位：< 50 元 = 0.01 元，≥ 50 元 = 0.05 元
- 交易成本：ETF 證交稅 0.10%（僅課賣方）、手續費 3 折（單筆最低 20 元）、每筆約 19 萬（整張）
- 切分方式：嚴格依日期切分 Train(60%) / Val(20%) / Test(20%, 完全未碰過)
- 純本機讀取與建模，不含任何網路請求或下單功能。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    sys_stdout = __import__("sys").stdout
    sys_stdout.reconfigure(errors="replace")
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_1M = REPO_ROOT / "data" / "1m"
EVENTS_FILE = Path(__file__).resolve().parent / "twse_events.json"   # 由 fetch_twse_events.py 產生
EVENTS = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
OVERSEAS = frozenset(EVENTS["overseas"])   # 含國外成分股：沒有 10% 漲跌幅限制
EXCLUDED_SUFFIX = ("L", "R", "B", "D")
NOTIONAL = 190_000.0
COMM_RATE = 0.001425
COMM_DISC = 0.30
MIN_COMM = 20.0
ETF_TAX = 0.0010


def etf_tick_arr(prices: np.ndarray) -> np.ndarray:
    return np.where(prices < 50.0, 0.01, 0.05)


def comm_arr(notional: np.ndarray) -> np.ndarray:
    return np.maximum(MIN_COMM, np.floor(notional * COMM_RATE * COMM_DISC))


def apply_events(raw: Dict[str, pd.DataFrame], events: dict) -> Dict[str, pd.DataFrame]:
    """事件日 ref_price 改用官方參考價，並附上跨日特徵用的還原因子；成交價本身不動。"""
    out: Dict[str, pd.DataFrame] = {}
    for sym, df in raw.items():
        df = df.copy()
        px, vol = np.ones(len(df)), np.ones(len(df))
        for d, (prev, ref) in events["ref"].get(sym, {}).items():
            df.loc[df["date"] == d, "ref_price"] = ref
            px[(df["date"] < d).to_numpy()] *= ref / prev
        for d, ratio in events["split"].get(sym, {}).items():
            vol[(df["date"] < d).to_numpy()] *= ratio
        df["px_adj"], df["vol_adj"] = px, vol
        out[sym] = df
    return out


def load_all_1m(min_days: int = 25, events: dict = EVENTS) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for fp in sorted(DATA_1M.glob("*.csv")):
        sym = fp.stem.upper()
        if sym.endswith(EXCLUDED_SUFFIX):
            continue
        df = pd.read_csv(fp, encoding="utf-8-sig")
        if df.empty:
            continue
        df["date"] = df["date"].astype(str).str[:10]
        df["time"] = df["time"].astype(str).str[:5]
        for col in ("open", "high", "low", "close", "volume", "ref_price"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df = df[df["close"] > 0].copy()
        n_days = df["date"].nunique()
        if n_days < min_days:
            continue
        df["hh"] = df["time"].str[:2].astype(np.int32)
        df["mm"] = df["time"].str[3:5].astype(np.int32)
        df["min_idx"] = (df["hh"] - 9) * 60 + df["mm"]
        # 保留 09:00~13:24 連續盤 + 13:30 收盤集合競價
        df = df[((df["min_idx"] >= 0) & (df["min_idx"] <= 264)) | (df["time"] == "13:30")].copy()
        df = df.sort_values(["date", "time"]).drop_duplicates(["date", "time"]).reset_index(drop=True)
        out[sym] = df.drop(columns=["hh", "mm", "average"], errors="ignore")
    return apply_events(out, events)


def resample_day_symbol(df: pd.DataFrame, tf: int) -> pd.DataFrame:
    """將單檔 1 分 K 精準合成為 tf 分 K；13:30 集合競價保留為獨立最後一根。"""
    adj = [c for c in ("px_adj", "vol_adj") if c in df.columns]
    cols = ["date", "time", "min_idx", "open", "high", "low", "close", "volume", "ref_price"] + adj
    if tf == 1:
        return df[cols].copy()
    cont = df[df["time"] != "13:30"].copy()
    auc = df[df["time"] == "13:30"][cols].copy()
    cont["bucket"] = cont["min_idx"] // tf
    agg = cont.groupby(["date", "bucket"], as_index=False, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        ref_price=("ref_price", "first"),
        **{c: (c, "first") for c in adj},
    )
    # 標籤固定用該格起點：首分鐘無成交時若沿用第一根的時間，會對不到 0050 與市場廣度的同步特徵
    agg["min_idx"] = (agg["bucket"] * tf).astype(np.int32)
    agg["time"] = [f"{9 + i // 60:02d}:{i % 60:02d}" for i in agg["min_idx"]]
    agg = agg.drop(columns=["bucket"])
    res = pd.concat([agg, auc], ignore_index=True)
    res = res.sort_values(["date", "time"]).reset_index(drop=True)
    return res


def build_symbol_features(sym: str, df_tf: pd.DataFrame, tf: int, mkt_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """嚴格因果特徵工程（只使用 <= 當根收盤 與 前一日資訊）。"""
    df = df_tf.copy()
    df["symbol"] = sym

    # 確保 ref_price 有值（若缺失則用前一日收盤）
    daily = df.groupby("date", as_index=False, sort=True).agg(
        d_open=("open", "first"),
        d_high=("high", "max"),
        d_low=("low", "min"),
        d_close=("close", "last"),
        d_vol=("volume", "sum"),
        d_ref=("ref_price", "first"),
        d_px_adj=("px_adj", "first"),
    )
    daily["d_adj_close"] = daily["d_close"] * daily["d_px_adj"]   # 除權息／分割還原，只用於跨日比較
    daily["d_prev_close"] = daily["d_close"].shift(1)
    daily["ref_fill"] = np.where(daily["d_ref"] > 0, daily["d_ref"], daily["d_prev_close"].fillna(daily["d_open"]))
    # 前一日特徵（嚴格 shift(1)）
    daily["prev_day_ret"] = (daily["d_close"] / daily["ref_fill"] - 1.0).shift(1) * 100.0
    daily["prev_day_range_pct"] = ((daily["d_high"] - daily["d_low"]) / daily["ref_fill"]).shift(1) * 100.0
    daily["avg_range_10d"] = daily["prev_day_range_pct"].rolling(10, min_periods=3).mean()
    daily["prev_day_vol"] = daily["d_vol"].shift(1)
    daily["avg_vol_10d"] = daily["prev_day_vol"].rolling(10, min_periods=3).mean()
    daily["prev_5d_ret"] = (daily["d_adj_close"] / daily["d_adj_close"].shift(5) - 1.0).shift(1) * 100.0
    daily["ma20_prev"] = daily["d_adj_close"].rolling(20, min_periods=10).mean().shift(1)
    daily["prev_ma20_dist"] = (daily["d_adj_close"].shift(1) / daily["ma20_prev"] - 1.0) * 100.0
    daily["prev_close_pos"] = ((daily["d_close"] - daily["d_low"]) / (daily["d_high"] - daily["d_low"] + 1e-9)).shift(1)
    # 前一日尾盤 30 分鐘報酬（12:55 -> 13:30）
    tail_sub = df[df["time"] >= "12:55"].groupby("date", as_index=False).agg(t_open=("open", "first"), t_close=("close", "last"))
    tail_sub["tail_ret"] = (tail_sub["t_close"] / tail_sub["t_open"] - 1.0) * 100.0
    daily = daily.merge(tail_sub[["date", "tail_ret"]], on="date", how="left")
    daily["prev_last30m_ret"] = daily["tail_ret"].shift(1)

    df = df.merge(
        daily[["date", "ref_fill", "d_open", "prev_day_ret", "prev_day_range_pct", "avg_range_10d",
               "avg_vol_10d", "prev_5d_ret", "prev_ma20_dist", "prev_close_pos", "prev_last30m_ret"]],
        on="date",
        how="left",
    )
    df["ref_price"] = df["ref_fill"]

    # 當日累計量／VWAP／標準差（只用當日連續盤 <= i）
    g = df.groupby("date", sort=False)
    df["tp_bar"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df["cum_v"] = g["volume"].cumsum()
    df["pv"] = df["tp_bar"] * df["volume"]
    df["pv2"] = (df["tp_bar"] ** 2) * df["volume"]
    df["cum_pv"] = g["pv"].cumsum()
    df["cum_pv2"] = g["pv2"].cumsum()
    safe_v = np.where(df["cum_v"] > 0, df["cum_v"], np.nan)
    df["vwap"] = np.where(df["cum_v"] > 0, df["cum_pv"] / safe_v, df["close"])
    var = np.maximum(0.0, np.where(df["cum_v"] > 0, df["cum_pv2"] / safe_v - df["vwap"] ** 2, 0.0))
    df["sigma"] = np.maximum(np.sqrt(var), df["vwap"] * 0.003)
    df["vwap_dist_pct"] = (df["close"] / df["vwap"] - 1.0) * 100.0
    df["vwap_z"] = (df["close"] - df["vwap"]) / (df["sigma"] + 1e-9)

    # 當日累計高低點
    df["day_high_so_far"] = g["high"].cummax()
    df["day_low_so_far"] = g["low"].cummin()
    df["dyn_range_pct"] = (df["day_high_so_far"] - df["day_low_so_far"]) / (df["ref_price"] + 1e-9) * 100.0
    df["pos_in_day_range"] = (df["close"] - df["day_low_so_far"]) / (df["day_high_so_far"] - df["day_low_so_far"] + 1e-9)
    df["dist_day_high_pct"] = (df["close"] / (df["day_high_so_far"] + 1e-9) - 1.0) * 100.0
    df["dist_day_low_pct"] = (df["close"] / (df["day_low_so_far"] + 1e-9) - 1.0) * 100.0

    # 09:00~09:14 ORB 高低（僅在 min_idx >= 15 後有效）
    orb = df[df["min_idx"] < 15].groupby("date", as_index=False).agg(orb_hi=("high", "max"), orb_lo=("low", "min"))
    df = df.merge(orb, on="date", how="left")
    g = df.groupby("date", sort=False)
    df["above_orb15"] = np.where(df["min_idx"] >= 15, (df["close"] > df["orb_hi"]).astype(np.float32), 0.0)
    df["below_orb15"] = np.where(df["min_idx"] >= 15, (df["close"] < df["orb_lo"]).astype(np.float32), 0.0)
    df["orb15_pos"] = np.where(
        df["min_idx"] >= 15,
        (df["close"] - df["orb_lo"]) / (df["orb_hi"] - df["orb_lo"] + 1e-9),
        0.5,
    )

    # 報酬與動能（以「分鐘」對齊，方便跨週期比較！）
    def _lag_ret(bars: int) -> pd.Series:
        prev = g["close"].shift(bars)
        return (df["close"] / prev - 1.0) * 100.0

    b5 = max(1, round(5 / tf))
    b15 = max(1, round(15 / tf))
    b30 = max(1, round(30 / tf))
    df["ret_1b"] = _lag_ret(1)
    df["ret_2b"] = _lag_ret(2)
    df["ret_3b"] = _lag_ret(3)
    df["ret_5m"] = _lag_ret(b5)
    df["ret_15m"] = _lag_ret(b15)
    df["ret_30m"] = _lag_ret(b30)
    df["ret_from_open"] = (df["close"] / (df["d_open"] + 1e-9) - 1.0) * 100.0
    df["ret_from_ref"] = (df["close"] / (df["ref_price"] + 1e-9) - 1.0) * 100.0
    df["gap_pct"] = (df["d_open"] / (df["ref_price"] + 1e-9) - 1.0) * 100.0

    # VWAP 斜率與站上比例
    df["vwap_slope_5m"] = (df["vwap"] / g["vwap"].shift(b5) - 1.0) * 100.0
    df["above_vwap"] = (df["close"] > df["vwap"]).astype(np.float32)
    df["bar_idx_in_day"] = g.cumcount() + 1
    df["frac_above_vwap"] = df.groupby("date", sort=False)["above_vwap"].cumsum() / df["bar_idx_in_day"]

    # K 棒型態
    span = df["high"] - df["low"] + 1e-9
    df["bar_range_pct"] = (df["high"] - df["low"]) / (df["close"] + 1e-9) * 100.0
    df["body_ratio"] = (df["close"] - df["open"]) / span
    df["upper_wick_ratio"] = (df["high"] - np.maximum(df["open"], df["close"])) / span
    df["lower_wick_ratio"] = (np.minimum(df["open"], df["close"]) - df["low"]) / span

    # RSI(14) 與 EMA20 乖離（當日內計算）
    diff = g["close"].diff()
    up = np.maximum(diff, 0.0)
    dn = np.maximum(-diff, 0.0)
    df["_up"] = up
    df["_dn"] = dn
    avg_up = df.groupby("date", sort=False)["_up"].transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    avg_dn = df.groupby("date", sort=False)["_dn"].transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    df["rsi_14"] = 100.0 - 100.0 / (1.0 + avg_up / (avg_dn + 1e-9))
    ema20 = g["close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    df["dist_ema20_pct"] = (df["close"] / (ema20 + 1e-9) - 1.0) * 100.0

    # 成交量特徵 & 同時段 RVOL（只用前 10 個交易日！）
    vol_ma10 = g["volume"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    vol_ma30 = g["volume"].transform(lambda s: s.shift(1).rolling(30, min_periods=5).mean())
    df["vol_ratio_10b"] = df["volume"] / (vol_ma10 + 1e-9)
    df["vol_ratio_30b"] = df["volume"] / (vol_ma30 + 1e-9)
    df["signed_vol"] = np.sign(df["close"] - df["open"]) * df["volume"]
    sv_5 = df.groupby("date", sort=False)["signed_vol"].transform(lambda s: s.rolling(b5, min_periods=1).sum())
    tv_5 = g["volume"].transform(lambda s: s.rolling(b5, min_periods=1).sum())
    df["signed_vol_imb_5m"] = sv_5 / (tv_5 + 1e-9)
    df["zero_vol"] = (df["volume"] <= 0).astype(np.float32)
    df["zero_vol_frac_5m"] = df.groupby("date", sort=False)["zero_vol"].transform(lambda s: s.rolling(b5, min_periods=1).mean())

    # 同時段歷史累計量（shift 1 day，避免未來洩漏）
    df = df.sort_values(["time", "date"]).reset_index(drop=True)
    df["cum_v_adj"] = df["cum_v"] * df["vol_adj"]
    df["cum_v_base"] = df.groupby("time", sort=False)["cum_v_adj"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    df["rvol_same_time"] = df["cum_v_adj"] / (df["cum_v_base"] + 1e-9)
    df = df.sort_values(["date", "time"]).reset_index(drop=True)

    # 波動與跳動陷阱特徵
    df["tr_bar_pct"] = (df["high"] - df["low"]) / (df["close"] + 1e-9) * 100.0
    df["atr_14_pct"] = df.groupby("date", sort=False)["tr_bar_pct"].transform(lambda s: s.rolling(14, min_periods=3).mean())
    df["tick_pct"] = etf_tick_arr(df["close"].to_numpy()) / df["close"].to_numpy() * 100.0
    df["price_log"] = np.log(df["close"].to_numpy())

    # 規則觸發標記（給 Part A 規則搜尋使用）
    prev_close = df.groupby("date", sort=False)["close"].shift(1)
    prev_vwap = df.groupby("date", sort=False)["vwap"].shift(1)
    df["cross_up_vwap"] = ((prev_close <= prev_vwap) & (df["close"] > df["vwap"])).astype(np.int8)
    df["cross_dn_vwap"] = ((prev_close >= prev_vwap) & (df["close"] < df["vwap"])).astype(np.int8)
    prev_orb_hi = df.groupby("date", sort=False)["above_orb15"].shift(1).fillna(0.0)
    prev_orb_lo = df.groupby("date", sort=False)["below_orb15"].shift(1).fillna(0.0)
    df["new_orb_hi"] = ((df["above_orb15"] == 1) & (prev_orb_hi == 0)).astype(np.int8)
    df["new_orb_lo"] = ((df["below_orb15"] == 1) & (prev_orb_lo == 0)).astype(np.int8)

    # 大盤 0050 與全市場廣度（同步 <= bar i）
    if mkt_df is not None:
        df = df.merge(mkt_df, on=["date", "time"], how="left")
        df["rel_str_0050_5m"] = df["ret_5m"] - df["m0050_ret_5m"]
        df["rel_str_0050_15m"] = df["ret_15m"] - df["m0050_ret_15m"]
        df["rel_str_0050_open"] = df["ret_from_open"] - df["m0050_ret_open"]

    # 清理暫存欄
    drop_cols = ["tp_bar", "pv", "pv2", "cum_pv", "cum_pv2", "_up", "_dn", "signed_vol", "zero_vol", "ref_fill", "cum_v_base", "orb_hi", "orb_lo"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df


def compute_outcomes_for_day(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    min_idx: np.ndarray,
    ref_price: float,
    *,
    side: int,         # +1 LONG, -1 SHORT
    tp_pct: Optional[float],
    sl_pct: Optional[float],
    max_hold_min: Optional[int],
    slip_ticks: float,
    eval_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    向量化版：對單一標的單日的每根 K 棒 i（或 eval_mask 為 True 的列），
    收盤決定 → i+1 開盤成交，回傳扣費後淨報酬率（%）。
    同根同時觸及 TP 與 SL 一律保守先停損；限價停利需穿價 1 檔。
    """
    n = len(opens)
    out = np.full(n, np.nan, dtype=np.float32)
    if n < 3:
        return out
    ticks = etf_tick_arr(opens)
    if ref_price > 0:
        lu_raw = ref_price * 1.10
        tu = 0.01 if lu_raw < 50.0 else 0.05
        lim_up = math.floor(round(lu_raw / tu, 8)) * tu
        ld_raw = ref_price * 0.90
        td = 0.01 if ld_raw < 50.0 else 0.05
        lim_dn = math.ceil(round(ld_raw / td, 8)) * td
        locked = (highs == lows) & (((side == -1) & (lows >= lim_up - 1e-6)) | ((side == 1) & (highs <= lim_dn + 1e-6)))
    else:
        locked = np.zeros(n, dtype=bool)
    unlocked = ~locked

    if eval_mask is None:
        valid_i = np.flatnonzero((min_idx[:-2] <= 240) & (min_idx[1:-1] < 264) & unlocked[1:-1] & (opens[1:-1] > 0))
    else:
        valid_i = np.flatnonzero(eval_mask[:-2] & (min_idx[:-2] <= 240) & (min_idx[1:-1] < 264) & unlocked[1:-1] & (opens[1:-1] > 0))
    if len(valid_i) == 0:
        return out

    # 快速 2D 上三角矩陣路徑（單日最多 266×266 ≈ 70k 元素，< 0.1ms/日）
    k = len(valid_i)
    ei = valid_i + 1
    raw_ep = opens[ei]
    ep = raw_ep + side * slip_ticks * ticks[ei]
    lots = np.maximum(1, np.floor(NOTIONAL / (ep * 1000.0)))
    shares = lots * 1000.0

    j_idx = np.arange(n)[None, :]              # (1, n)
    active = (j_idx >= ei[:, None]) & unlocked[None, :]  # (k, n)

    INF = 1e18
    # 1) 停損首次觸及 index
    if sl_pct is not None:
        sl_px = ep * (1.0 - side * sl_pct / 100.0)
        if side == 1:
            hit_sl_m = active & (lows[None, :] <= sl_px[:, None])
        else:
            hit_sl_m = active & (highs[None, :] >= sl_px[:, None])
        has_sl = hit_sl_m.any(axis=1)
        j_sl = np.where(has_sl, hit_sl_m.argmax(axis=1), n)
    else:
        sl_px = np.zeros(k)
        j_sl = np.full(k, n, dtype=np.int32)

    # 2) 停利首次觸及 index（嚴格穿價 1 檔）
    if tp_pct is not None:
        tp_px = ep * (1.0 + side * tp_pct / 100.0)
        tp_buf = np.where(tp_px < 50.0, 0.01, 0.05)
        if side == 1:
            hit_tp_m = active & (highs[None, :] >= (tp_px + tp_buf - 1e-9)[:, None])
        else:
            hit_tp_m = active & (lows[None, :] <= (tp_px - tp_buf + 1e-9)[:, None])
        has_tp = hit_tp_m.any(axis=1)
        j_tp = np.where(has_tp, hit_tp_m.argmax(axis=1), n)
    else:
        tp_px = np.zeros(k)
        j_tp = np.full(k, n, dtype=np.int32)

    # 3) 最大持有分鐘首次觸及 index
    if max_hold_min is not None:
        end_min = min_idx[ei] + max_hold_min
        hit_t_m = active & (min_idx[None, :] >= end_min[:, None])
        has_t = hit_t_m.any(axis=1)
        j_t = np.where(has_t, hit_t_m.argmax(axis=1), n)
    else:
        j_t = np.full(k, n, dtype=np.int32)

    # 決定最早出場（同根 SL & TP → SL 優先；EOD = n-1）
    j_eod = np.full(k, n - 1, dtype=np.int32)
    j_min = np.minimum(np.minimum(j_sl, j_tp), np.minimum(j_t, j_eod))

    is_sl = (j_sl == j_min) & (j_sl < n)
    is_tp = (~is_sl) & (j_tp == j_min) & (j_tp < n)
    is_eod = (~is_sl) & (~is_tp) & (j_min == n - 1)
    is_time = (~is_sl) & (~is_tp) & (~is_eod)

    exit_px = closes[j_min].copy()
    if np.any(is_sl):
        jm = j_min[is_sl]
        gapped = jm > ei[is_sl]
        slp = sl_px[is_sl]
        op = opens[jm]
        if side == 1:
            raw_x = np.where(gapped, np.minimum(slp, op), slp)
        else:
            raw_x = np.where(gapped, np.maximum(slp, op), slp)
        tj = etf_tick_arr(raw_x)
        exit_px[is_sl] = raw_x - side * slip_ticks * tj
    if np.any(is_tp):
        jm = j_min[is_tp]
        gapped = jm > ei[is_tp]
        tpp = tp_px[is_tp]
        op = opens[jm]
        if side == 1:
            exit_px[is_tp] = np.where(gapped, np.maximum(tpp, op), tpp)
        else:
            exit_px[is_tp] = np.where(gapped, np.minimum(tpp, op), tpp)
    if np.any(is_time):
        jm = j_min[is_time]
        cl = closes[jm]
        tj = etf_tick_arr(cl)
        exit_px[is_time] = cl - side * slip_ticks * tj

    entry_n = ep * shares
    exit_n = exit_px * shares
    sell_n = exit_n if side == 1 else entry_n
    comm = comm_arr(entry_n) + comm_arr(exit_n)
    tax = np.floor(sell_n * ETF_TAX)
    net = side * (exit_n - entry_n) - comm - tax
    out[valid_i] = (net / entry_n) * 100.0
    return out


def compute_outcomes_panel(df: pd.DataFrame, *, side: int, tp_pct: Optional[float], sl_pct: Optional[float],
                           max_hold_min: Optional[int], slip_ticks: float,
                           eval_mask: Optional[np.ndarray] = None) -> np.ndarray:
    res = np.full(len(df), np.nan, dtype=np.float32)
    sym_arr = df["symbol"].to_numpy()
    date_arr = df["date"].to_numpy()
    o_arr = df["open"].to_numpy(dtype=np.float64)
    h_arr = df["high"].to_numpy(dtype=np.float64)
    l_arr = df["low"].to_numpy(dtype=np.float64)
    c_arr = df["close"].to_numpy(dtype=np.float64)
    m_arr = df["min_idx"].to_numpy(dtype=np.int32)
    r_arr = np.where(df["symbol"].isin(OVERSEAS), 0.0, df["ref_price"].to_numpy(dtype=np.float64))   # 0 = 無漲跌停

    # 用 numpy 找到每個 (symbol, date) 的邊界
    n = len(df)
    if n == 0:
        return res
    changed = np.empty(n, dtype=bool)
    changed[0] = True
    changed[1:] = (sym_arr[1:] != sym_arr[:-1]) | (date_arr[1:] != date_arr[:-1])
    bounds = np.flatnonzero(changed)
    ends = np.append(bounds[1:], n)
    for start, end in zip(bounds, ends):
        em = eval_mask[start:end] if eval_mask is not None else None
        if em is not None and not em.any():
            continue
        res[start:end] = compute_outcomes_for_day(
            o_arr[start:end], h_arr[start:end], l_arr[start:end], c_arr[start:end], m_arr[start:end],
            float(r_arr[start]), side=side, tp_pct=tp_pct, sl_pct=sl_pct,
            max_hold_min=max_hold_min, slip_ticks=slip_ticks, eval_mask=em,
        )
    return res


def stats_from_trades(rets: np.ndarray, dates: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(rets)
    r = rets[mask]
    d = dates[mask]
    if len(r) == 0:
        return {"n": 0, "days": 0, "wr": 0.0, "mean_pct": 0.0, "mean_twd": 0.0, "pf": 0.0, "t_daily": 0.0}
    wins = r[r > 0]
    losses = -r[r <= 0]
    pf = float(wins.sum() / losses.sum()) if len(losses) > 0 and losses.sum() > 0 else float("inf")
    # 每日平均報酬計算日群聚 t 值
    df_tmp = pd.DataFrame({"d": d, "r": r})
    daily = df_tmp.groupby("d")["r"].mean().to_numpy()
    sd = float(np.std(daily, ddof=1)) if len(daily) > 1 else 0.0
    t_daily = float(np.mean(daily) / (sd / math.sqrt(len(daily)))) if sd > 0 else 0.0
    return {
        "n": int(len(r)),
        "days": int(len(daily)),
        "wr": float(np.mean(r > 0) * 100.0),
        "mean_pct": float(np.mean(r)),
        "mean_twd": float(np.mean(r) / 100.0 * NOTIONAL),
        "pf": pf,
        "t_daily": t_daily,
    }


def first_per_day(df_sub: pd.DataFrame, mask: np.ndarray, ret_col: str) -> Tuple[np.ndarray, np.ndarray]:
    """每檔每日最多只取『第一筆』觸發的訊號（無重疊、無灌水）。"""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.array([]), np.array([])
    syms = df_sub["symbol"].to_numpy()[idx]
    dates = df_sub["date"].to_numpy()[idx]
    rets = df_sub[ret_col].to_numpy()[idx]
    seen = set()
    keep_r, keep_d = [], []
    for s, d, r in zip(syms, dates, rets):
        if not np.isfinite(r):
            continue
        k = (s, d)
        if k not in seen:
            seen.add(k)
            keep_r.append(r)
            keep_d.append(d)
    return np.array(keep_r, dtype=np.float64), np.array(keep_d)


FEATURE_COLS = [
    "min_idx", "ret_1b", "ret_2b", "ret_3b", "ret_5m", "ret_15m", "ret_30m",
    "ret_from_open", "ret_from_ref", "gap_pct",
    "vwap_dist_pct", "vwap_z", "vwap_slope_5m", "frac_above_vwap",
    "dyn_range_pct", "pos_in_day_range", "dist_day_high_pct", "dist_day_low_pct",
    "above_orb15", "below_orb15", "orb15_pos",
    "bar_range_pct", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
    "rsi_14", "dist_ema20_pct",
    "vol_ratio_10b", "vol_ratio_30b", "rvol_same_time", "signed_vol_imb_5m", "zero_vol_frac_5m",
    "atr_14_pct", "tick_pct", "price_log",
    "prev_day_ret", "prev_day_range_pct", "avg_range_10d", "prev_5d_ret",
    "prev_ma20_dist", "prev_close_pos", "prev_last30m_ret",
    "m0050_ret_5m", "m0050_ret_15m", "m0050_ret_open", "m0050_vwap_z",
    "mkt_breadth_5m", "mkt_pct_above_vwap",
    "rel_str_0050_5m", "rel_str_0050_15m", "rel_str_0050_open",
]


# 面板只留後續會用到的欄位，特徵存 float32（建模本來就轉 float32），記憶體約省一半
# 規則門檻會比較的欄位保留 float64：量比常剛好落在 1.5，轉 float32 會進位而誤觸發
RULE_COLS = ("min_idx", "vol_ratio_10b", "rvol_same_time", "vwap_z", "vwap_slope_5m", "ret_1b")
PANEL_COLS = ["symbol", "date", "time", "open", "high", "low", "close", "volume", "ref_price",
              "cross_up_vwap", "cross_dn_vwap", "new_orb_hi", "new_orb_lo"] + FEATURE_COLS


def build_panel_for_tf(raw_1m: Dict[str, pd.DataFrame], tf: int) -> pd.DataFrame:
    t0 = time.time()
    resampled: Dict[str, pd.DataFrame] = {}
    for sym, df in raw_1m.items():
        resampled[sym] = resample_day_symbol(df, tf)

    # 先算全市場廣度與 0050 同步指標
    frames_mkt = []
    b5 = max(1, round(5 / tf))
    b15 = max(1, round(15 / tf))
    m0050 = None
    for sym, rdf in resampled.items():
        g = rdf.groupby("date", sort=False)
        r5 = (rdf["close"] / g["close"].shift(b5) - 1.0) * 100.0
        r15 = (rdf["close"] / g["close"].shift(b15) - 1.0) * 100.0
        dopen = g["open"].transform("first")
        ro = (rdf["close"] / (dopen + 1e-9) - 1.0) * 100.0
        cv = g["volume"].cumsum()
        cpv = ((rdf["high"] + rdf["low"] + rdf["close"]) / 3.0 * rdf["volume"]).groupby(rdf["date"], sort=False).cumsum()
        vw = np.where(cv > 0, cpv / np.where(cv > 0, cv, np.nan), rdf["close"])
        abv = (rdf["close"] > vw).astype(np.float32)
        frames_mkt.append(pd.DataFrame({"date": rdf["date"], "time": rdf["time"], "r5": r5, "abv": abv}))
        if sym == "0050":
            cpv2 = (((rdf["high"] + rdf["low"] + rdf["close"]) / 3.0) ** 2 * rdf["volume"]).groupby(rdf["date"], sort=False).cumsum()
            sv = np.where(cv > 0, cv, np.nan)
            var = np.maximum(0.0, np.where(cv > 0, cpv2 / sv - vw ** 2, 0.0))
            sig = np.maximum(np.sqrt(var), vw * 0.003)
            m0050 = pd.DataFrame({
                "date": rdf["date"], "time": rdf["time"],
                "m0050_ret_5m": r5, "m0050_ret_15m": r15, "m0050_ret_open": ro,
                "m0050_vwap_z": (rdf["close"] - vw) / (sig + 1e-9),
            })
    all_mkt = pd.concat(frames_mkt, ignore_index=True)
    breadth = all_mkt.groupby(["date", "time"], as_index=False).agg(
        mkt_breadth_5m=("r5", "mean"),
        mkt_pct_above_vwap=("abv", "mean"),
    )
    mkt_df = breadth.merge(m0050, on=["date", "time"], how="left") if m0050 is not None else breadth

    parts = []
    for sym, rdf in resampled.items():
        f = build_symbol_features(sym, rdf, tf, mkt_df=mkt_df)
        parts.append(f[PANEL_COLS].astype({c: np.float32 for c in FEATURE_COLS if c not in RULE_COLS}))
    panel = pd.concat(parts, ignore_index=True)
    # 僅保留 09:05 ~ 13:00 的可進場連續盤 K 棒，並保留所有 K 棒供 outcome 計算！
    panel = panel.sort_values(["symbol", "date", "time"]).reset_index(drop=True)
    print(f"  [{tf}m] 建立完成：{len(panel):,} 根 K 棒｜{panel['symbol'].nunique()} 檔｜{panel['date'].nunique()} 日（{time.time()-t0:.1f}s）")
    return panel


def run_rule_search(panel: pd.DataFrame, tf: int, slip: float, tr_end: str, va_end: str) -> List[dict]:
    exits = [
        ("TP0.5/SL0.3", 0.5, 0.3, None),
        ("TP1.0/SL0.5", 1.0, 0.5, None),
        ("TP1.5/SL0.75", 1.5, 0.75, None),
        ("TP1.0/SL1.0", 1.0, 1.0, None),
        ("無TP/SL0.5", None, 0.5, None),
        ("無TP/SL1.0", None, 1.0, None),
        ("純抱30m", None, None, 30),
        ("純抱EOD", None, None, None),
    ]
    # 限制進場時段 09:20 ~ 12:00（與主程式一致，亦對照 ORB 09:15~10:30）
    in_win = (panel["min_idx"] >= 20) & (panel["min_idx"] <= 180)
    rules = [
        ("LONG", "vwap_brk_L", in_win & (panel["cross_up_vwap"] == 1) & (panel["vol_ratio_10b"] >= 1.5)),
        ("LONG", "vwap_pb_L", in_win & (panel["vwap_z"].between(-0.2, 0.6)) & (panel["vwap_slope_5m"] > 0.05) & (panel["ret_1b"] > 0)),
        ("LONG", "orb15_L", (panel["min_idx"] >= 15) & (panel["min_idx"] <= 90) & (panel["new_orb_hi"] == 1) & (panel["rvol_same_time"] >= 1.5)),
        ("LONG", "fade_m2s_L", in_win & (panel["vwap_z"] <= -2.0) & (panel["ret_1b"] > 0)),
        ("SHORT", "vwap_brk_S", in_win & (panel["cross_dn_vwap"] == 1) & (panel["vol_ratio_10b"] >= 1.5)),
        ("SHORT", "vwap_rej_S", in_win & (panel["vwap_z"].between(-0.6, 0.2)) & (panel["vwap_slope_5m"] < -0.05) & (panel["ret_1b"] < 0)),
        ("SHORT", "orb15_S", (panel["min_idx"] >= 15) & (panel["min_idx"] <= 90) & (panel["new_orb_lo"] == 1) & (panel["rvol_same_time"] >= 1.5)),
        ("SHORT", "fade_p2s_S", in_win & (panel["vwap_z"] >= 2.0) & (panel["ret_1b"] < 0)),
    ]

    rows = []
    dates = panel["date"].to_numpy()
    m_tr = dates <= tr_end
    m_va = (dates > tr_end) & (dates <= va_end)
    m_te = dates > va_end

    union_long = np.zeros(len(panel), dtype=bool)
    union_short = np.zeros(len(panel), dtype=bool)
    rule_masks = []
    for side_lbl, rname, rmask in rules:
        rm = rmask.to_numpy(dtype=bool)
        rule_masks.append((side_lbl, rname, rm))
        if side_lbl == "LONG":
            union_long |= rm
        else:
            union_short |= rm

    for ename, tp, sl, mh in exits:
        y_l = compute_outcomes_panel(panel, side=1, tp_pct=tp, sl_pct=sl, max_hold_min=mh, slip_ticks=slip, eval_mask=union_long)
        y_s = compute_outcomes_panel(panel, side=-1, tp_pct=tp, sl_pct=sl, max_hold_min=mh, slip_ticks=slip, eval_mask=union_short)
        panel["_y_l"] = y_l
        panel["_y_s"] = y_s
        for side_lbl, rname, rm in rule_masks:
            col = "_y_l" if side_lbl == "LONG" else "_y_s"
            s_tr = stats_from_trades(*first_per_day(panel, rm & m_tr, col))
            s_va = stats_from_trades(*first_per_day(panel, rm & m_va, col))
            s_te = stats_from_trades(*first_per_day(panel, rm & m_te, col))
            rows.append({
                "tf": tf, "slip": slip, "side": side_lbl, "rule": rname, "exit": ename,
                "tr_n": s_tr["n"], "tr_pct": s_tr["mean_pct"], "tr_t": s_tr["t_daily"],
                "va_n": s_va["n"], "va_pct": s_va["mean_pct"], "va_t": s_va["t_daily"],
                "te_n": s_te["n"], "te_pct": s_te["mean_pct"], "te_wr": s_te["wr"], "te_twd": s_te["mean_twd"], "te_t": s_te["t_daily"],
            })
    panel.drop(columns=["_y_l", "_y_s"], inplace=True, errors="ignore")
    return rows


def run_ml_for_tf(panel: pd.DataFrame, tf: int, slip: float, tr_end: str, va_end: str) -> List[dict]:
    """用 Ridge + LightGBM 預測「扣費與滑價後的期望淨報酬 %」，門檻僅在 Val 挑選，Test 完全盲測。"""
    targets = [
        ("TP1.0/SL0.5", 1.0, 0.5, None),
        ("TP1.5/SL0.75", 1.5, 0.75, None),
        ("無TP/SL0.5", None, 0.5, None),
        ("純抱30m", None, None, 30),
        ("純抱EOD", None, None, None),
    ]
    # 僅在正常可交易連續盤 09:05 ~ 12:30 訓練與預測
    elig = (panel["min_idx"] >= 5) & (panel["min_idx"] <= 210)
    # 排除無歷史均價暖機的前 10 日（avg_range_10d 為空）
    elig = elig & panel["avg_range_10d"].notna()
    feat_cols = [c for c in FEATURE_COLS if c in panel.columns]

    # 預先取特徵矩陣（對 LightGBM 可原生吃 NaN；對 Ridge 用 Train 中位數補值）
    sub_idx = np.flatnonzero(elig.to_numpy())
    sub = panel.iloc[sub_idx].copy().reset_index(drop=True)
    X_all = sub[feat_cols].to_numpy(dtype=np.float32)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)
    dates_sub = sub["date"].to_numpy()
    m_tr = dates_sub <= tr_end
    m_va = (dates_sub > tr_end) & (dates_sub <= va_end)
    m_te = dates_sub > va_end

    # 對 1m 資料做適度抽樣訓練以兼顧速度（不抽樣 Val/Test！）
    tr_all_idx = np.flatnonzero(m_tr)
    if len(tr_all_idx) > 250_000:
        rng = np.random.default_rng(42)
        tr_fit_idx = np.sort(rng.choice(tr_all_idx, size=250_000, replace=False))
    else:
        tr_fit_idx = tr_all_idx

    # Ridge 補值與標準化（嚴格只 fit Train）
    med = np.nanmedian(X_all[tr_fit_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isnan(X_all), med, X_all)
    scaler = StandardScaler()
    X_sc_tr = scaler.fit_transform(X_imp[tr_fit_idx])
    X_sc_all = scaler.transform(X_imp)

    results = []
    elig_mask = elig.to_numpy(dtype=bool)
    for ename, tp, sl, mh in targets:
        for side_val, side_lbl in ((1, "LONG"), (-1, "SHORT")):
            y_full = compute_outcomes_panel(panel, side=side_val, tp_pct=tp, sl_pct=sl, max_hold_min=mh, slip_ticks=slip, eval_mask=elig_mask)
            y_sub = y_full[sub_idx]
            ok_fit = np.isfinite(y_sub[tr_fit_idx])
            fidx = tr_fit_idx[ok_fit]
            ok_va = np.isfinite(y_sub) & m_va
            ok_te = np.isfinite(y_sub) & m_te
            if len(fidx) < 2000 or ok_va.sum() < 500 or ok_te.sum() < 500:
                continue

            # Baseline: 全市場不挑選直接隨機／均勻
            base_te = stats_from_trades(y_sub[ok_te], dates_sub[ok_te])

            # 1) Ridge
            ridge = Ridge(alpha=1000.0)
            ridge.fit(X_sc_tr[ok_fit], y_sub[fidx])
            p_ridge = ridge.predict(X_sc_all).astype(np.float32)

            # 2) LightGBM (淺樹強正則，避免背答案)
            va_idx = np.flatnonzero(ok_va)
            model = lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                min_child_samples=500,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=5.0,
                reg_lambda=20.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_all[fidx], y_sub[fidx],
                eval_set=[(X_all[va_idx], y_sub[va_idx])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            p_lgb = model.predict(X_all).astype(np.float32)

            for mname, preds in (("Ridge", p_ridge), ("LightGBM", p_lgb)):
                sub["_ret"] = y_sub
                # 在 Val 挑選預測門檻（測試：絕對正值門檻 與 Val 前 1%、3%、5% 分位）
                va_preds = preds[ok_va]
                cands = [
                    ("pred>0%", 0.0),
                    ("pred>0.05%", 0.05),
                    ("ValTop5%", float(np.quantile(va_preds, 0.95))),
                    ("ValTop1%", float(np.quantile(va_preds, 0.99))),
                ]
                best = None
                for tlabel, thr in cands:
                    s_va = stats_from_trades(*first_per_day(sub, m_va & (preds > thr), "_ret"))
                    if s_va["n"] >= 30:
                        score = s_va["mean_pct"]
                        if best is None or score > best[0]:
                            best = (score, tlabel, thr, s_va)
                if best is None:
                    continue
                _, tlabel, thr, s_va = best
                r_te, d_te = first_per_day(sub, m_te & (preds > thr), "_ret")
                s_te = stats_from_trades(r_te, d_te)
                # 另記錄前 5 重要特徵（僅 LightGBM）
                top_feats = ""
                if mname == "LightGBM":
                    imp = model.feature_importances_
                    top_i = np.argsort(imp)[::-1][:5]
                    top_feats = ", ".join(feat_cols[k] for k in top_i)
                results.append({
                    "tf": tf, "slip": slip, "side": side_lbl, "exit": ename, "model": mname,
                    "thr_lbl": tlabel, "thr": thr,
                    "base_te_pct": base_te["mean_pct"],
                    "va_n": s_va["n"], "va_pct": s_va["mean_pct"], "va_t": s_va["t_daily"],
                    "te_n": s_te["n"], "te_days": s_te["days"], "te_wr": s_te["wr"],
                    "te_pct": s_te["mean_pct"], "te_twd": s_te["mean_twd"],
                    "te_pf": s_te["pf"], "te_t": s_te["t_daily"],
                    "top_feats": top_feats,
                })
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="1,2,3,5")
    ap.add_argument("--slips", default="0.5,0.0")
    args = ap.parse_args()
    tfs = [int(x) for x in args.tfs.split(",")]
    slips = [float(x) for x in args.slips.split(",")]

    raw_1m = load_all_1m(min_days=25)
    print(f"載入 {len(raw_1m)} 檔一般型 ETF 1 分 K：{', '.join(sorted(raw_1m))}")
    all_dates = sorted({d for df in raw_1m.values() for d in df["date"].unique()})
    print(f"原始日期：{all_dates[0]} ~ {all_dates[-1]}（{len(all_dates)} 個交易日）")
    # 暖機前 10 個交易日不進 Train（但用於計算 RVOL/MA20）
    eff_dates = all_dates[10:]
    tr_end = eff_dates[int(len(eff_dates) * 0.60)]
    va_end = eff_dates[int(len(eff_dates) * 0.80)]
    print(f"嚴格時間切分：Train <= {tr_end} | Val {tr_end} < d <= {va_end} | Test > {va_end}")
    print(f"  （有效樣本日：Train {sum(1 for d in eff_dates if d <= tr_end)} / Val {sum(1 for d in eff_dates if tr_end < d <= va_end)} / Test {sum(1 for d in eff_dates if d > va_end)} 日）")

    all_rule_rows: List[dict] = []
    all_ml_rows: List[dict] = []

    for tf in tfs:
        print("\n" + "=" * 116)
        print(f"【處理時間週期：{tf} 分 K】")
        print("=" * 116)
        panel = build_panel_for_tf(raw_1m, tf)
        for slip in slips:
            t0 = time.time()
            rr = run_rule_search(panel, tf, slip, tr_end, va_end)
            all_rule_rows.extend(rr)
            print(f"  [規則搜尋] {tf}m slip={slip} 完成（{len(rr)} 組，{time.time()-t0:.1f}s）")
            t1 = time.time()
            mr = run_ml_for_tf(panel, tf, slip, tr_end, va_end)
            all_ml_rows.extend(mr)
            print(f"  [ML 建模]  {tf}m slip={slip} 完成（{len(mr)} 組，{time.time()-t1:.1f}s）")

    df_r = pd.DataFrame(all_rule_rows)
    df_m = pd.DataFrame(all_ml_rows)
    out_dir = Path(__file__).resolve().parent
    df_r.to_csv(out_dir / "etf_multitf_rules.csv", index=False, encoding="utf-8-sig")
    df_m.to_csv(out_dir / "etf_multitf_ml.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 116)
    print("【總結一：規則型策略 × (1/2/3/5 分K) × (做多/做空) — 依 Val 期望值排序 Top 12】")
    print("=" * 116)
    for slip in slips:
        sub = df_r[df_r["slip"] == slip].copy()
        n_te_pos = int(((sub["te_pct"] > 0) & (sub["te_n"] >= 30)).sum())
        n_all_pos = int(((sub["tr_pct"] > 0) & (sub["va_pct"] > 0) & (sub["te_pct"] > 0) & (sub["te_n"] >= 30)).sum())
        print(f"\n  --- slip={slip} 檔｜共 {len(sub)} 組｜Test為正(n>=30): {n_te_pos} 組｜三期皆正: {n_all_pos} 組 ---")
        top = sub[sub["va_n"] >= 30].sort_values("va_pct", ascending=False).head(12)
        print(f"  {'tf':>3} {'方向':<5} {'規則':<11} {'出場':<13} | {'Tr%':>7} {'Tr_t':>6} | {'Va%':>7} {'Va_t':>6} | {'Te筆':>5} {'Te勝%':>6} {'Te%':>7} {'Te元':>8} {'Te_t':>6}")
        for _, r in top.iterrows():
            print(
                f"  {int(r['tf']):>2}m {r['side']:<5} {r['rule']:<11} {r['exit']:<13} | "
                f"{r['tr_pct']:>+6.3f}% {r['tr_t']:>+6.2f} | {r['va_pct']:>+6.3f}% {r['va_t']:>+6.2f} | "
                f"{int(r['te_n']):>5} {r['te_wr']:>5.1f}% {r['te_pct']:>+6.3f}% {r['te_twd']:>+7,.0f} {r['te_t']:>+6.2f}"
            )

    print("\n" + "=" * 116)
    print("【總結二：機器學習（Ridge vs LightGBM）— 依 Val 期望值排序 Top 15（Test 為完全盲測！）】")
    print("=" * 116)
    for slip in slips:
        sub = df_m[df_m["slip"] == slip].copy()
        n_te_pos = int(((sub["te_pct"] > 0) & (sub["te_n"] >= 20)).sum())
        n_sig_pos = int(((sub["te_pct"] > 0) & (sub["te_t"] >= 2.0) & (sub["te_n"] >= 20)).sum())
        print(f"\n  --- slip={slip} 檔｜共 {len(sub)} 組｜Test為正(n>=20): {n_te_pos} 組｜Test顯著正(t>=2.0): {n_sig_pos} 組 ---")
        top = sub.sort_values("va_pct", ascending=False).head(15)
        print(f"  {'tf':>3} {'模型':<8} {'方向':<5} {'出場':<13} {'門檻':<10} | {'Va筆':>4} {'Va%':>7} {'Va_t':>6} | {'Te筆':>4} {'Te勝%':>6} {'Te%':>7} {'基準%':>7} {'Te元':>7} {'Te_t':>6}")
        for _, r in top.iterrows():
            print(
                f"  {int(r['tf']):>2}m {r['model']:<8} {r['side']:<5} {r['exit']:<13} {r['thr_lbl']:<10} | "
                f"{int(r['va_n']):>4} {r['va_pct']:>+6.3f}% {r['va_t']:>+6.2f} | "
                f"{int(r['te_n']):>4} {r['te_wr']:>5.1f}% {r['te_pct']:>+6.3f}% {r['base_te_pct']:>+6.3f}% {r['te_twd']:>+6,.0f} {r['te_t']:>+6.2f}"
            )
            if r["top_feats"]:
                print(f"       ↳ Top特徵: {r['top_feats']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

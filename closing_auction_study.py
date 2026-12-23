#!/usr/bin/env python3
"""
尾盤最後一盤（13:25~13:30 收盤集合競價）±1% 波動預測研究 (closing_auction_study.py)
==========================================================================
回答問題：「能否只用 13:25 以前（<= 13:20 K 棒收盤）已知資訊，
統計預測某檔股票在最後一盤（13:20 收盤 → 13:30 收盤集合競價）會不會漲跌超過 1%？」

特點：
  - 純 Python 標準庫實作（免安裝 numpy / sklearn / pandas）：
    * L2 正則化邏輯斯迴歸（Newton-Raphson IRLS）
    * 精確 ROC-AUC（含平手處理）、PR-AUC（Average Precision）、Brier Score 與 Brier Skill Score
  - 嚴格時序切分：前 60% 交易日為樣本內（IS，擬合標準化參數與模型權重）、
    後 40% 交易日為樣本外（OOS，只做預測驗證），絕不打亂時間順序、絕不偷看 13:30 資訊。
  - 同時評估：
    1. 波動幅度事件：|r_auc| >= 1.0%（能不能提前預警「尾盤容易甩尾」）
    2. 方向事件：r_auc >= +1.0% / r_auc <= -1.0%（能不能預測甩哪邊）
    3. 實戰交易損益：若 13:25 依方向進場、13:30 出場，扣 3 折手續費＋0.15% 當沖稅後能否賺錢
  - 註：富邦 5 分 K 無 13:25 K 棒，13:20 K 棒涵蓋 13:20~13:25 連續撮合，13:30 為最後一盤集合競價。
  - 純讀本機 data/5m/ CSV 與計算，不含任何下單功能。

使用範例：
  .venv\\Scripts\\python.exe closing_auction_study.py --symbols 2344
  .venv\\Scripts\\python.exe closing_auction_study.py --symbols 2344,2303,2337
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bt2_engine import load_symbol_csv
from strategy_core import compute_vwap_and_bands
from tw_market import CostModel, apply_slippage, tick_size

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DATA_DIR = Path(__file__).resolve().parent / "data" / "5m"
SPLIT_FRAC = 0.60
NOTIONAL = 190_000.0

FEATURE_NAMES = [
    "intraday_range",        # 當日振幅 (high-low)/open
    "abs_ret_from_ref",      # 距昨收絕對幅度
    "near_limit",            # 是否逼近漲跌停 (|ret_ref| >= 7%)
    "ret_from_ref",          # 距昨收有號報酬
    "ret_from_open",         # 開盤至 13:25 有號報酬
    "ret_last_15m",          # 13:05→13:25 動能
    "ret_last_30m",          # 12:50→13:25 動能
    "vwap_dist",             # 13:25 收盤相對 VWAP 乖離
    "close_pos",             # 收盤在當日區間位置 (0~1)
    "late_vol_surge",        # 尾盤 15 分鐘量能 / 盤中均量
    "tick_pct",              # 1 檔跳動幅度 %
    "prev_abs_r_auc",        # 前一日尾盤絕對跳動
    "prev_r_auc",            # 前一日尾盤有號跳動
    "hist_auc_vol_10d",      # 過去 10 日尾盤波動標準差
    "prev_auc_vol_share",    # 前一日最後一盤成交量佔全日比
    "is_friday",             # 星期五
    "is_month_end",          # 月底最後 2 個交易日
    "is_msci_month_end",     # MSCI 調整月 (2/5/8/11) 最後交易日
    "is_settlement_day",     # 台指期結算日（每月第三個週三）
]


@dataclass
class AuctionRow:
    symbol: str
    date: str
    p_1320: float
    p_1330: float
    v_1330: float
    v_total: float
    r_auc: float
    features: List[float]


def _is_third_wednesday(d: date) -> bool:
    return d.weekday() == 2 and 15 <= d.day <= 21


def _build_rows(symbol: str, raw: Dict[str, Tuple[float, list]]) -> List[AuctionRow]:
    dates = sorted(raw)
    date_objs = {d: date.fromisoformat(d) for d in dates}
    # 預先計算每月最後 2 個交易日與最後 1 個交易日（行事曆資訊，非價格未來資訊）
    by_month: Dict[str, List[str]] = {}
    for d in dates:
        by_month.setdefault(d[:7], []).append(d)
    month_end_2 = {d for ds in by_month.values() for d in ds[-2:]}
    msci_end = {ds[-1] for m, ds in by_month.items() if int(m[5:7]) in (2, 5, 8, 11)}

    rows: List[AuctionRow] = []
    hist_r_auc: List[float] = []
    prev_auc_share: Optional[float] = None
    last_close: Optional[float] = None

    for d in dates:
        ref, cs = raw[d]
        if len(cs) < 15:
            continue
        b1320 = next((c for c in cs if c.time == "13:20"), None)
        b1330 = next((c for c in cs if c.time == "13:30"), None)
        if b1320 is None or b1330 is None or b1320.close <= 0 or b1330.close <= 0:
            last_close = cs[-1].close
            continue

        # 只用 <= 13:20 的 K 棒計算所有特徵（絕不碰 13:30）
        pre = compute_vwap_and_bands([c for c in cs if c.time <= "13:20"])
        if len(pre) < 10:
            continue
        o0 = pre[0].open
        p20 = pre[-1].close
        vwap20 = pre[-1].vwap if pre[-1].vwap > 0 else p20
        hi = max(c.high for c in pre)
        lo = min(c.low for c in pre)
        rng = hi - lo
        ref_p = ref if ref > 0 else (last_close if last_close else o0)

        def _close_at(t: str) -> float:
            found = [c.close for c in pre if c.time <= t]
            return found[-1] if found else p20

        p_1305 = _close_at("13:05")
        p_1250 = _close_at("12:50")
        ret_ref = (p20 / ref_p - 1.0) if ref_p > 0 else 0.0
        late_bars = [c for c in pre if c.time >= "13:05"]
        earlier_bars = [c for c in pre if c.time < "13:05"]
        late_avg = statistics.fmean(c.volume for c in late_bars) if late_bars else 0.0
        early_avg = statistics.fmean(c.volume for c in earlier_bars) if earlier_bars else 0.0
        late_surge = (late_avg / early_avg) if early_avg > 0 else 1.0

        r_auc = b1330.close / b1320.close - 1.0
        dt = date_objs[d]

        # 需有至少 10 天歷史尾盤紀錄才進入建模集合，避免初期缺值
        if len(hist_r_auc) >= 10 and prev_auc_share is not None:
            recent10 = hist_r_auc[-10:]
            feats = [
                (rng / o0) if o0 > 0 else 0.0,
                abs(ret_ref),
                1.0 if abs(ret_ref) >= 0.07 else 0.0,
                ret_ref,
                (p20 / o0 - 1.0) if o0 > 0 else 0.0,
                (p20 / p_1305 - 1.0) if p_1305 > 0 else 0.0,
                (p20 / p_1250 - 1.0) if p_1250 > 0 else 0.0,
                (p20 / vwap20 - 1.0) if vwap20 > 0 else 0.0,
                ((p20 - lo) / rng) if rng > 0 else 0.5,
                min(late_surge, 10.0),
                tick_size(p20) / p20,
                abs(hist_r_auc[-1]),
                hist_r_auc[-1],
                statistics.pstdev(recent10),
                prev_auc_share,
                1.0 if dt.weekday() == 4 else 0.0,
                1.0 if d in month_end_2 else 0.0,
                1.0 if d in msci_end else 0.0,
                1.0 if _is_third_wednesday(dt) else 0.0,
            ]
            v_tot = sum(c.volume for c in cs)
            rows.append(AuctionRow(symbol, d, p20, b1330.close, b1330.volume, v_tot, r_auc, feats))

        # 本日收盤後才更新「前一日」歷史
        hist_r_auc.append(r_auc)
        v_tot_today = sum(c.volume for c in cs)
        prev_auc_share = (b1330.volume / v_tot_today) if v_tot_today > 0 else 0.0
        last_close = b1330.close

    return rows


# ---------------------------------------------------------------------------
# 純 Python 線性代數與 L2 邏輯斯迴歸（IRLS）
# ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
    """高斯消去法（含部分選主元）。"""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        if abs(M[col][col]) < 1e-12:
            continue
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_standardizer(X: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    m = len(X[0])
    means = [statistics.fmean(row[j] for row in X) for j in range(m)]
    stds = []
    for j in range(m):
        sd = statistics.pstdev(row[j] for row in X)
        stds.append(sd if sd > 1e-12 else 1.0)
    return means, stds


def apply_standardizer(X: Sequence[Sequence[float]], means: Sequence[float], stds: Sequence[float]) -> List[List[float]]:
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def fit_logistic_l2(X: Sequence[Sequence[float]], y: Sequence[int], l2: float = 5.0, max_iter: int = 40) -> List[float]:
    """擬合含截距項的 L2 正則化邏輯斯迴歸（截距不罰）。回傳 [w0, w1, ..., wm]。"""
    n = len(X)
    m = len(X[0])
    p_base = min(max(sum(y) / n, 1e-4), 1.0 - 1e-4)
    w = [math.log(p_base / (1.0 - p_base))] + [0.0] * m
    for _ in range(max_iter):
        grad = [0.0] * (m + 1)
        H = [[0.0] * (m + 1) for _ in range(m + 1)]
        for i in range(n):
            xi = X[i]
            z = w[0] + sum(w[j + 1] * xi[j] for j in range(m))
            pi = _sigmoid(z)
            diff = pi - y[i]
            wt = max(pi * (1.0 - pi), 1e-8)
            grad[0] += diff
            H[0][0] += wt
            for j in range(m):
                xj = xi[j]
                grad[j + 1] += diff * xj
                H[0][j + 1] += wt * xj
                H[j + 1][0] += wt * xj
                for k in range(j, m):
                    H[j + 1][k + 1] += wt * xj * xi[k]
        for j in range(m):
            grad[j + 1] += l2 * w[j + 1]
            H[j + 1][j + 1] += l2
            for k in range(j + 1, m):
                H[k + 1][j + 1] = H[j + 1][k + 1]
        H[0][0] += 1e-6
        step = _solve_linear(H, grad)
        max_step = max(abs(s) for s in step)
        w = [w[j] - step[j] for j in range(m + 1)]
        if max_step < 1e-6:
            break
    return w


def predict_proba(X: Sequence[Sequence[float]], w: Sequence[float]) -> List[float]:
    m = len(w) - 1
    return [_sigmoid(w[0] + sum(w[j + 1] * row[j] for j in range(m))) for row in X]


# ---------------------------------------------------------------------------
# 統計評估指標
# ---------------------------------------------------------------------------


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def pr_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = sum(y_true)
    if pos == 0:
        return float("nan")
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    tp = 0
    ap = 0.0
    for idx, (_, yt) in enumerate(pairs, start=1):
        if yt == 1:
            tp += 1
            ap += tp / idx
    return ap / pos


def brier_score(y_true: Sequence[int], probs: Sequence[float]) -> float:
    return statistics.fmean((p - y) ** 2 for y, p in zip(y_true, probs))


def _evaluate_binary(
    title: str,
    X_is_raw: List[List[float]],
    y_is: List[int],
    X_oos_raw: List[List[float]],
    y_oos: List[int],
    feat_subset: Optional[List[int]] = None,
    l2: float = 10.0,
) -> Tuple[List[float], List[float]]:
    if feat_subset is not None:
        X_is_sub = [[r[j] for j in feat_subset] for r in X_is_raw]
        X_oos_sub = [[r[j] for j in feat_subset] for r in X_oos_raw]
        names = [FEATURE_NAMES[j] for j in feat_subset]
    else:
        X_is_sub, X_oos_sub, names = X_is_raw, X_oos_raw, FEATURE_NAMES

    base_is = sum(y_is) / len(y_is)
    base_oos = sum(y_oos) / len(y_oos)
    if sum(y_is) < 5 or sum(y_oos) < 3:
        print(f"  [{title}] 正樣本太少（IS {sum(y_is)} / OOS {sum(y_oos)}），無法穩定建模。")
        return [base_is] * len(y_oos), [0.0] * len(names)

    means, stds = fit_standardizer(X_is_sub)
    X_is = apply_standardizer(X_is_sub, means, stds)
    X_oos = apply_standardizer(X_oos_sub, means, stds)
    w = fit_logistic_l2(X_is, y_is, l2=l2)
    p_oos = predict_proba(X_oos, w)
    p_is = predict_proba(X_is, w)

    brier_naive = brier_score(y_oos, [base_is] * len(y_oos))
    brier_mod = brier_score(y_oos, p_oos)
    bss = 1.0 - brier_mod / brier_naive if brier_naive > 0 else 0.0
    auc_is = roc_auc(y_is, p_is)
    auc_oos = roc_auc(y_oos, p_oos)
    ap_oos = pr_auc(y_oos, p_oos)

    # Top 10% 預測最高機率樣本的命中率 vs 基準率
    k = max(1, len(y_oos) // 10)
    top_idx = sorted(range(len(y_oos)), key=lambda i: p_oos[i], reverse=True)[:k]
    prec_top10 = sum(y_oos[i] for i in top_idx) / k
    lift_top10 = prec_top10 / base_oos if base_oos > 0 else float("nan")

    print(
        f"  {title:<22} | IS AUC={auc_is:.3f} | OOS AUC={auc_oos:.3f} | PR-AUC={ap_oos:.3f} "
        f"(基準={base_oos:.3f}) | Brier={brier_mod:.4f} (BSS={bss:+.3f}) | "
        f"Top10%命中={prec_top10 * 100:.1f}% ({lift_top10:.2f}x)"
    )
    return p_oos, w[1:]


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def analyze_symbol(sym: str) -> None:
    path = DATA_DIR / f"{sym}.csv"
    if not path.exists():
        print(f"[略過] 找不到 {path}")
        return
    raw = load_symbol_csv(path)
    rows = _build_rows(sym, raw)
    if len(rows) < 100:
        print(f"[略過] {sym} 樣本不足（{len(rows)} 日）")
        return

    split_idx = int(len(rows) * SPLIT_FRAC)
    is_rows, oos_rows = rows[:split_idx], rows[split_idx:]
    all_r = [r.r_auc for r in rows]
    abs_r = [abs(x) for x in all_r]
    oos_abs = [abs(r.r_auc) for r in oos_rows]

    print("=" * 116)
    print(f"標的：{sym}｜有效交易日：{len(rows)}（{rows[0].date} ~ {rows[-1].date}）")
    print(f"切分：IS {len(is_rows)} 日（< {oos_rows[0].date}）｜OOS {len(oos_rows)} 日（>= {oos_rows[0].date}）")
    print("=" * 116)

    # 1. 尾盤分布統計
    n_big = sum(1 for x in abs_r if x >= 0.01)
    n_up = sum(1 for x in all_r if x >= 0.01)
    n_dn = sum(1 for x in all_r if x <= -0.01)
    n_oos_big = sum(1 for x in oos_abs if x >= 0.01)
    n_oos_up = sum(1 for r in oos_rows if r.r_auc >= 0.01)
    n_oos_dn = sum(1 for r in oos_rows if r.r_auc <= -0.01)
    print(f"【分布統計】13:20 收盤 → 13:30 集合競價收盤報酬：")
    print(f"  全期：平均 {statistics.fmean(all_r) * 100:+.3f}%｜標準差 {statistics.pstdev(all_r) * 100:.3f}%｜"
          f"|r|中位 {_percentile(abs_r, 0.5) * 100:.2f}%｜p90 {_percentile(abs_r, 0.9) * 100:.2f}%｜"
          f"p95 {_percentile(abs_r, 0.95) * 100:.2f}%｜最大 {_percentile(abs_r, 1.0) * 100:.2f}%")
    print(f"  發生率（全期）：|r|>=1%：{n_big}/{len(rows)} ({n_big / len(rows) * 100:.1f}%)｜"
          f">=+1%：{n_up} ({n_up / len(rows) * 100:.1f}%)｜<=-1%：{n_dn} ({n_dn / len(rows) * 100:.1f}%)")
    print(f"  發生率（OOS ）：|r|>=1%：{n_oos_big}/{len(oos_rows)} ({n_oos_big / len(oos_rows) * 100:.1f}%)｜"
          f">=+1%：{n_oos_up} ({n_oos_up / len(oos_rows) * 100:.1f}%)｜<=-1%：{n_oos_dn} ({n_oos_dn / len(oos_rows) * 100:.1f}%)")

    # 2. 前 10 大尾盤波動事件
    print("\n【歷史前 8 大尾盤跳動日】")
    for r in sorted(rows, key=lambda x: abs(x.r_auc), reverse=True)[:8]:
        tags = []
        if r.features[FEATURE_NAMES.index("is_msci_month_end")]:
            tags.append("MSCI月底")
        elif r.features[FEATURE_NAMES.index("is_month_end")]:
            tags.append("月底")
        if r.features[FEATURE_NAMES.index("is_settlement_day")]:
            tags.append("期指結算")
        if r.features[FEATURE_NAMES.index("near_limit")]:
            tags.append("近漲跌停")
        tag_str = "、".join(tags) if tags else "-"
        print(f"  {r.date}  13:20={r.p_1320:>6.2f} → 13:30={r.p_1330:>6.2f} ({r.r_auc * 100:>+6.2f}%)  "
              f"尾盤量={r.v_1330:>7.0f}張 ({r.v_1330 / max(r.v_total, 1) * 100:>4.1f}%)  標記：{tag_str}")

    # 3. 統計模型評估（嚴格 OOS）
    X_is = [r.features for r in is_rows]
    X_oos = [r.features for r in oos_rows]
    y_big_is = [1 if abs(r.r_auc) >= 0.01 else 0 for r in is_rows]
    y_big_oos = [1 if abs(r.r_auc) >= 0.01 else 0 for r in oos_rows]
    y_up_is = [1 if r.r_auc >= 0.01 else 0 for r in is_rows]
    y_up_oos = [1 if r.r_auc >= 0.01 else 0 for r in oos_rows]
    y_dn_is = [1 if r.r_auc <= -0.01 else 0 for r in is_rows]
    y_dn_oos = [1 if r.r_auc <= -0.01 else 0 for r in oos_rows]
    y_pos_is = [1 if r.r_auc > 0 else 0 for r in is_rows]
    y_pos_oos = [1 if r.r_auc > 0 else 0 for r in oos_rows]

    print("\n【OOS 預測力評估】（BSS > 0 代表贏過猜基準率；AUC 0.5 = 瞎猜）")
    vol_idx = [FEATURE_NAMES.index("intraday_range"), FEATURE_NAMES.index("hist_auc_vol_10d"),
               FEATURE_NAMES.index("abs_ret_from_ref")]
    p_big_vol, _ = _evaluate_binary("|r|>=1% (僅波動率基準)", X_is, y_big_is, X_oos, y_big_oos, feat_subset=vol_idx, l2=5.0)
    p_big_all, w_big = _evaluate_binary("|r|>=1% (全19特徵)", X_is, y_big_is, X_oos, y_big_oos, l2=15.0)
    p_up, w_up = _evaluate_binary("r>=+1% (急拉事件)", X_is, y_up_is, X_oos, y_up_oos, l2=15.0)
    p_dn, w_dn = _evaluate_binary("r<=-1% (急殺事件)", X_is, y_dn_is, X_oos, y_dn_oos, l2=15.0)
    p_dir, w_dir = _evaluate_binary("r>0 (純方向漲跌)", X_is, y_pos_is, X_oos, y_pos_oos, l2=25.0)

    # 4. 關鍵預測因子（IS 標準化權重前 6 大）
    print("\n【|r|>=1% 模型前 6 大特徵權重（IS 標準化係數）】")
    for fname, wt in sorted(zip(FEATURE_NAMES, w_big), key=lambda x: abs(x[1]), reverse=True)[:6]:
        print(f"  {fname:<22} {wt:>+.3f}")

    # 5. 實戰交易驗證（純方向模型在 OOS 扣真實當沖成本）
    print("\n【OOS 實戰可交易性檢查】（13:25 進場 → 13:30 集合競價零滑價出場｜3 折手續費＋當沖稅 0.15%）")
    for slip_ticks in (0.0, 1.0):
        cm = CostModel(commission_discount=0.30, day_trade_tax_rate=0.0015, slippage_ticks=slip_ticks)
        for thr in (0.55, 0.60):
            nets = []
            for row, pr in zip(oos_rows, p_dir):
                if pr >= thr:
                    side = "LONG"
                elif pr <= 1.0 - thr:
                    side = "SHORT"
                else:
                    continue
                ep = apply_slippage(row.p_1320, slip_ticks, +1 if side == "LONG" else -1)
                xp = row.p_1330
                sh = max(1, int(NOTIONAL // (ep * 1000))) * 1000
                gross = (xp - ep) * sh * (1 if side == "LONG" else -1)
                comm, tax = cm.round_trip(side, ep, xp, sh)
                nets.append(gross - comm - tax)
            if nets:
                wr = sum(1 for x in nets if x > 0) / len(nets)
                sd = statistics.stdev(nets) if len(nets) > 1 else 0.0
                t_val = (statistics.fmean(nets) / (sd / math.sqrt(len(nets)))) if sd > 0 else 0.0
                print(f"  滑價 {slip_ticks:.0f} 檔｜信心門檻 {thr:.2f}：{len(nets):>3} 筆｜勝率 {wr * 100:>5.1f}%｜"
                      f"每筆期望 {statistics.fmean(nets):>+7,.0f} 元｜累計 {sum(nets):>+9,.0f} 元｜t={t_val:+.2f}")
            else:
                print(f"  滑價 {slip_ticks:.0f} 檔｜信心門檻 {thr:.2f}：  0 筆觸發")

    # 6. 簡單 MSCI / 月底 檢定
    msci_rows = [r for r in rows if r.features[FEATURE_NAMES.index("is_msci_month_end")]]
    norm_rows = [r for r in rows if not r.features[FEATURE_NAMES.index("is_msci_month_end")]]
    if msci_rows:
        m_big = sum(1 for r in msci_rows if abs(r.r_auc) >= 0.01) / len(msci_rows)
        n_big_r = sum(1 for r in norm_rows if abs(r.r_auc) >= 0.01) / len(norm_rows)
        print(f"\n【行事曆對照】MSCI 調整月月底（n={len(msci_rows)}）：|r|>=1% 發生率 {m_big * 100:.1f}% "
              f"vs 一般日 {n_big_r * 100:.1f}%｜MSCI 均 |r|={statistics.fmean(abs(r.r_auc) for r in msci_rows) * 100:.2f}%")
    print()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="尾盤最後一盤（13:20→13:30）±1% 統計預測驗證")
    ap.add_argument("--symbols", default="2344", help="逗號分隔代號（預設 2344 華邦電）")
    args = ap.parse_args(argv)
    for s in [x.strip() for x in args.symbols.split(",") if x.strip()]:
        analyze_symbol(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

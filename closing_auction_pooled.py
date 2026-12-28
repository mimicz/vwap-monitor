#!/usr/bin/env python3
"""
多檔合併尾盤最後一盤（13:20→13:30）波動預警模型 (closing_auction_pooled.py)
==========================================================================
把本地 data/5m/ 內所有個股（不含 0050 / 00631L）合併訓練，解決單一標的（如 2344）
樣本內正樣本過少的問題（從 2 筆 → 上千筆）。

嚴格驗證原則：
  - 依「日期」做 60% 樣本內（IS）/ 40% 樣本外（OOS）時序切分（同日所有股票同在 IS 或同在 OOS，
    避免跨股票的同日大盤事件洩漏）。
  - 所有特徵皆只使用 <= 13:20 K 棒收盤資訊與前一日歷史（複用 closing_auction_study._build_rows）。
  - 除整體 103 檔 OOS ROC-AUC、PR-AUC、Brier Skill Score、校準表外，
    額外拆開檢視華邦電（2344）、旺宏（2337）、聯電（2303）三檔的表現，
    並驗證「純方向」與「急拉/急殺」在扣真實成本＋日損益 t 值下是否具可交易性。

純讀本地資料與運算，不含任何下單或網路連線功能。

使用範例：
  .venv\\Scripts\\python.exe closing_auction_pooled.py
  .venv\\Scripts\\python.exe closing_auction_pooled.py --focus 2344,2337,2303
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bt2_engine import load_symbol_csv
from closing_auction_study import (
    AuctionRow, FEATURE_NAMES, _build_rows, apply_standardizer, brier_score,
    fit_standardizer, pr_auc, predict_proba, roc_auc, _sigmoid, _solve_linear,
)
from tw_market import CostModel, apply_slippage

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

DATA_DIR = Path(__file__).resolve().parent / "data" / "5m"
SPLIT_FRAC = 0.60
NOTIONAL = 190_000.0


def fit_logistic_l2_fast(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    *,
    l2: float = 50.0,
    max_iter: int = 15,
) -> List[float]:
    """針對 5 萬筆以上合併資料最佳化的純 Python L2 邏輯斯迴歸（IRLS / Newton-Raphson）。"""
    n = len(X)
    m = len(X[0])
    d = m + 1
    p_base = min(max(sum(y) / n, 1e-4), 1.0 - 1e-4)
    w = [math.log(p_base / (1.0 - p_base))] + [0.0] * m
    exp = math.exp
    rng_m = range(m)
    # 預先展開為 [1.0, x0, x1, ...] 減少內層索引偏移
    X_aug = [[1.0] + list(r) for r in X]
    rng_d = range(d)

    for _ in range(max_iter):
        grad = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for i in range(n):
            xi = X_aug[i]
            z = 0.0
            for j in rng_d:
                z += w[j] * xi[j]
            if z >= 30.0:
                pi = 1.0
            elif z <= -30.0:
                pi = 0.0
            else:
                pi = 1.0 / (1.0 + exp(-z))
            diff = pi - y[i]
            wt = pi * (1.0 - pi)
            if wt < 1e-8:
                wt = 1e-8
            for j in rng_d:
                xj = xi[j]
                grad[j] += diff * xj
                wxj = wt * xj
                Hj = H[j]
                for k in range(j, d):
                    Hj[k] += wxj * xi[k]
        # 對稱補齊與 L2 正則化（截距 j=0 不罰）
        for j in rng_m:
            jj = j + 1
            grad[jj] += l2 * w[jj]
            H[jj][jj] += l2
        H[0][0] += 1e-6
        for j in rng_d:
            for k in range(j + 1, d):
                H[k][j] = H[j][k]
        step = _solve_linear(H, grad)
        max_step = 0.0
        for j in rng_d:
            s = step[j]
            w[j] -= s
            if abs(s) > max_step:
                max_step = abs(s)
        if max_step < 1e-5:
            break
    return w


def split_by_date_rows(rows: Sequence[AuctionRow], frac: float = SPLIT_FRAC) -> Tuple[List[AuctionRow], List[AuctionRow], str]:
    dates = sorted({r.date for r in rows})
    split_date = dates[int(len(dates) * frac)]
    is_rows = [r for r in rows if r.date < split_date]
    oos_rows = [r for r in rows if r.date >= split_date]
    return is_rows, oos_rows, split_date


def eval_summary(title: str, y_is: Sequence[int], y_oos: Sequence[int], p_is: Sequence[float], p_oos: Sequence[float]) -> Dict[str, float]:
    base_is = sum(y_is) / len(y_is)
    base_oos = sum(y_oos) / len(y_oos)
    brier_naive = brier_score(y_oos, [base_is] * len(y_oos))
    brier_mod = brier_score(y_oos, p_oos)
    bss = (1.0 - brier_mod / brier_naive) if brier_naive > 0 else 0.0
    auc_is = roc_auc(y_is, p_is)
    auc_oos = roc_auc(y_oos, p_oos)
    ap_oos = pr_auc(y_oos, p_oos)
    k10 = max(1, len(y_oos) // 10)
    k5 = max(1, len(y_oos) // 20)
    order = sorted(range(len(y_oos)), key=lambda i: p_oos[i], reverse=True)
    prec10 = sum(y_oos[i] for i in order[:k10]) / k10
    prec5 = sum(y_oos[i] for i in order[:k5]) / k5
    print(
        f"  {title:<24} | IS AUC={auc_is:.3f} | OOS AUC={auc_oos:.3f} | PR-AUC={ap_oos:.3f} "
        f"(基準={base_oos:.3f}) | BSS={bss:+.3f} | Top10%={prec10 * 100:.1f}% ({prec10 / base_oos:.2f}x) "
        f"| Top5%={prec5 * 100:.1f}% ({prec5 / base_oos:.2f}x)"
    )
    return {"auc_is": auc_is, "auc_oos": auc_oos, "pr_auc": ap_oos, "bss": bss, "prec10": prec10, "prec5": prec5}


def print_calibration(y_oos: Sequence[int], p_oos: Sequence[float], bins: Sequence[Tuple[float, float]]) -> None:
    print("  預測機率區間              筆數    平均預測   實際發生率   倍率(vs基準)")
    base = sum(y_oos) / len(y_oos)
    for lo, hi in bins:
        idx = [i for i, p in enumerate(p_oos) if lo <= p < hi]
        if not idx:
            continue
        avg_p = statistics.fmean(p_oos[i] for i in idx)
        real = sum(y_oos[i] for i in idx) / len(idx)
        lift = real / base if base > 0 else float("nan")
        hi_label = f"{hi * 100:.0f}%" if hi < 1.0 else "100%"
        print(f"  [{lo * 100:>4.0f}% ~ {hi_label:>4})      {len(idx):>7,}   {avg_p * 100:>7.2f}%    {real * 100:>7.2f}%     {lift:>5.2f}x")


def daily_t_stat(rows: Sequence[AuctionRow], nets: Sequence[float]) -> Tuple[float, int]:
    by_day: Dict[str, float] = defaultdict(float)
    for r, net in zip(rows, nets):
        by_day[r.date] += net
    daily = list(by_day.values())
    n_days = len(daily)
    n = len(nets)
    if n_days < 2 or n == 0:
        return 0.0, n_days
    sd_daily = statistics.stdev(daily)
    se = (n_days / n) * sd_daily / math.sqrt(n_days)
    return (statistics.fmean(nets) / se) if se > 0 else 0.0, n_days


def eval_trading(oos_rows: Sequence[AuctionRow], p_dir: Sequence[float]) -> None:
    print("\n【OOS 實戰可交易性檢查】（13:25 進場 → 13:30 集合競價零滑價出場｜3 折手續費＋當沖稅 0.15%｜以日損益算 t 值）")
    for slip_ticks in (0.0, 1.0):
        cm = CostModel(commission_discount=0.30, day_trade_tax_rate=0.0015, slippage_ticks=slip_ticks)
        for thr in (0.55, 0.60, 0.65):
            picked_rows: List[AuctionRow] = []
            nets: List[float] = []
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
                picked_rows.append(row)
                nets.append(gross - comm - tax)
            if not nets:
                print(f"  滑價 {slip_ticks:.0f} 檔｜門檻 {thr:.2f}：     0 筆")
                continue
            wr = sum(1 for x in nets if x > 0) / len(nets)
            t_d, n_d = daily_t_stat(picked_rows, nets)
            print(
                f"  滑價 {slip_ticks:.0f} 檔｜門檻 {thr:.2f}：{len(nets):>6,} 筆（{n_d:>3} 天）｜"
                f"勝率 {wr * 100:>5.1f}%｜每筆期望 {statistics.fmean(nets):>+7,.0f} 元｜"
                f"累計 {sum(nets):>+12,.0f} 元｜日t={t_d:+.2f}"
            )


def load_pooled_rows(data_dir: Path = DATA_DIR) -> Tuple[List[AuctionRow], int]:
    all_rows: List[AuctionRow] = []
    n_syms = 0
    for fp in sorted(data_dir.glob("*.csv")):
        sym = fp.stem.split("_")[0]
        if sym.startswith("00"):  # 排除 ETF（0050 / 00631L）
            continue
        raw = load_symbol_csv(fp)
        rows = _build_rows(sym, raw)
        if rows:
            all_rows.extend(rows)
            n_syms += 1
    return all_rows, n_syms


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="多檔合併尾盤最後一盤（13:20→13:30）波動預警模型")
    ap.add_argument("--focus", default="2344,2337,2303", help="額外拆開檢視的標的代號")
    args = ap.parse_args(argv)

    print(f"載入 {DATA_DIR} 所有個股 5 分 K 中...")
    all_rows, n_syms = load_pooled_rows(DATA_DIR)
    is_rows, oos_rows, split_date = split_by_date_rows(all_rows, SPLIT_FRAC)
    n_days_tot = len({r.date for r in all_rows})
    n_days_is = len({r.date for r in is_rows})
    n_days_oos = len({r.date for r in oos_rows})

    y_big_is = [1 if abs(r.r_auc) >= 0.01 else 0 for r in is_rows]
    y_big_oos = [1 if abs(r.r_auc) >= 0.01 else 0 for r in oos_rows]
    y_up_is = [1 if r.r_auc >= 0.01 else 0 for r in is_rows]
    y_up_oos = [1 if r.r_auc >= 0.01 else 0 for r in oos_rows]
    y_dn_is = [1 if r.r_auc <= -0.01 else 0 for r in is_rows]
    y_dn_oos = [1 if r.r_auc <= -0.01 else 0 for r in oos_rows]
    y_pos_is = [1 if r.r_auc > 0 else 0 for r in is_rows]
    y_pos_oos = [1 if r.r_auc > 0 else 0 for r in oos_rows]

    print("=" * 124)
    print(f"合併資料集：{n_syms} 檔個股、{n_days_tot} 個交易日、共 {len(all_rows):,} 筆股日樣本")
    print(f"時序切分：IS {len(is_rows):,} 筆（{n_days_is} 天，< {split_date}）｜OOS {len(oos_rows):,} 筆（{n_days_oos} 天，>= {split_date}）")
    print(f"事件分布（|r|>=1%）：IS {sum(y_big_is):,} 筆 ({sum(y_big_is) / len(y_big_is) * 100:.2f}%)｜"
          f"OOS {sum(y_big_oos):,} 筆 ({sum(y_big_oos) / len(y_big_oos) * 100:.2f}%)")
    print(f"事件分布（>=+1% / <=-1%）：OOS 急拉 {sum(y_up_oos):,} 筆 ({sum(y_up_oos) / len(y_up_oos) * 100:.2f}%)｜"
          f"急殺 {sum(y_dn_oos):,} 筆 ({sum(y_dn_oos) / len(y_dn_oos) * 100:.2f}%)")
    print("=" * 124)

    X_is_raw = [r.features for r in is_rows]
    X_oos_raw = [r.features for r in oos_rows]

    # 基準模型：僅 tick_pct + hist_auc_vol_10d + intraday_range
    base_idx = [FEATURE_NAMES.index(k) for k in ("tick_pct", "hist_auc_vol_10d", "intraday_range")]
    Xb_is_sub = [[r[j] for j in base_idx] for r in X_is_raw]
    Xb_oos_sub = [[r[j] for j in base_idx] for r in X_oos_raw]
    mb, sb = fit_standardizer(Xb_is_sub)
    wb = fit_logistic_l2_fast(apply_standardizer(Xb_is_sub, mb, sb), y_big_is, l2=50.0)
    pb_is = predict_proba(apply_standardizer(Xb_is_sub, mb, sb), wb)
    pb_oos = predict_proba(apply_standardizer(Xb_oos_sub, mb, sb), wb)

    # 全 19 特徵標準化（僅用 IS）
    means, stds = fit_standardizer(X_is_raw)
    X_is = apply_standardizer(X_is_raw, means, stds)
    X_oos = apply_standardizer(X_oos_raw, means, stds)

    w_big = fit_logistic_l2_fast(X_is, y_big_is, l2=50.0)
    p_big_is = predict_proba(X_is, w_big)
    p_big_oos = predict_proba(X_oos, w_big)

    w_up = fit_logistic_l2_fast(X_is, y_up_is, l2=50.0)
    p_up_is = predict_proba(X_is, w_up)
    p_up_oos = predict_proba(X_oos, w_up)

    w_dn = fit_logistic_l2_fast(X_is, y_dn_is, l2=50.0)
    p_dn_is = predict_proba(X_is, w_dn)
    p_dn_oos = predict_proba(X_oos, w_dn)

    w_pos = fit_logistic_l2_fast(X_is, y_pos_is, l2=100.0)
    p_pos_is = predict_proba(X_is, w_pos)
    p_pos_oos = predict_proba(X_oos, w_pos)

    print("\n【103 檔合併 OOS 預測力總覽】（BSS > 0 才贏過瞎猜基準率；AUC 0.5 = 瞎猜）")
    eval_summary("|r|>=1% (僅3波動特徵)", y_big_is, y_big_oos, pb_is, pb_oos)
    eval_summary("|r|>=1% (全19特徵)", y_big_is, y_big_oos, p_big_is, p_big_oos)
    eval_summary("r>=+1% (急拉事件)", y_up_is, y_up_oos, p_up_is, p_up_oos)
    eval_summary("r<=-1% (急殺事件)", y_dn_is, y_dn_oos, p_dn_is, p_dn_oos)
    eval_summary("r>0 (純方向漲跌)", y_pos_is, y_pos_oos, p_pos_is, p_pos_oos)

    # 特徵權重
    print("\n【|r|>=1% 合併模型前 10 大預測因子（IS 標準化係數）】")
    for fname, wt in sorted(zip(FEATURE_NAMES, w_big[1:]), key=lambda x: abs(x[1]), reverse=True)[:10]:
        print(f"  {fname:<22} {wt:>+.3f}")

    # 校準表（|r|>=1%）
    print("\n【|r|>=1% 合併模型 OOS 校準表（預測機率 vs 實際發生率）】")
    print_calibration(y_big_oos, p_big_oos, [(0.0, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 1.0)])

    # 關鍵結構分組驗證
    msci_idx = FEATURE_NAMES.index("is_msci_month_end")
    lim_idx = FEATURE_NAMES.index("near_limit")
    me_idx = FEATURE_NAMES.index("is_month_end")
    print("\n【OOS 結構分組驗證（103 檔合併，真實發生率）】")
    for label, cond in (
        ("MSCI 調整月月底", lambda r: r.features[msci_idx] == 1.0),
        ("一般月底最後2日(非MSCI)", lambda r: r.features[me_idx] == 1.0 and r.features[msci_idx] == 0.0),
        ("13:25 距漲跌停 <=3% (|r|>=7%)", lambda r: r.features[lim_idx] == 1.0),
        ("其他一般交易日", lambda r: r.features[msci_idx] == 0.0 and r.features[me_idx] == 0.0 and r.features[lim_idx] == 0.0),
    ):
        sub = [r for r in oos_rows if cond(r)]
        if sub:
            rate = sum(1 for r in sub if abs(r.r_auc) >= 0.01) / len(sub)
            avg_abs = statistics.fmean(abs(r.r_auc) for r in sub)
            print(f"  {label:<28} n={len(sub):>6,}｜|r|>=1% 發生率 {rate * 100:>5.2f}%｜平均 |r|={avg_abs * 100:.3f}%")

    # 焦點個股檢視（用合併模型預測華邦電 / 旺宏 / 聯電）
    focus_syms = [s.strip() for s in args.focus.split(",") if s.strip()]
    print("\n【合併模型套用至焦點個股 OOS 表現】")
    for sym in focus_syms:
        idx = [i for i, r in enumerate(oos_rows) if r.symbol == sym]
        if not idx:
            continue
        ys = [y_big_oos[i] for i in idx]
        ps = [p_big_oos[i] for i in idx]
        ys_pos = [y_pos_oos[i] for i in idx]
        ps_pos = [p_pos_oos[i] for i in idx]
        base = sum(ys) / len(ys)
        b_naive = brier_score(ys, [sum(y_big_is) / len(y_big_is)] * len(ys))
        b_mod = brier_score(ys, ps)
        bss = (1.0 - b_mod / b_naive) if b_naive > 0 else 0.0
        k10 = max(1, len(ys) // 10)
        top = sorted(range(len(ys)), key=lambda j: ps[j], reverse=True)[:k10]
        p10 = sum(ys[j] for j in top) / k10
        print(
            f"  {sym} (n={len(ys)}, |r|>=1%={sum(ys)}筆/{base * 100:.1f}%)｜"
            f"波動 AUC={roc_auc(ys, ps):.3f} PR-AUC={pr_auc(ys, ps):.3f} BSS={bss:+.3f} "
            f"Top10%={p10 * 100:.1f}% ({p10 / base if base else 0:.2f}x)｜"
            f"方向 AUC={roc_auc(ys_pos, ps_pos):.3f}"
        )

    # 實戰交易檢驗
    eval_trading(oos_rows, p_pos_oos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

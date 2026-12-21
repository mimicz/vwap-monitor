#!/usr/bin/env python3
"""
開盤跳空策略的正式回測 (gap_study.py)
==========================================================================
跳空大漲做空（開盤進、收盤集合競價出），檢查：
  - 門檻 2%／3%／4% 是否都成立（相鄰參數要一致，不能只有某一個門檻好看）
  - 停損：不設／開盤價上方 2%／4%
  - 進場假設：參與開盤集合競價（0 檔，偏樂觀）／開盤後市價放空滑 1 檔／滑 1.5 檔
  - 樣本內（前 60% 交易日）與樣本外分開；t 值以每日損益計算
  - 對照組：每天所有標的都在開盤放空（不看跳空）→ 看跳空條件本身有沒有增加優勢
另附跳空大跌做多（同樣開盤進、收盤出）做對照。

只用開盤當下已知的資訊。純讀檔與計算；除權息參考價用 overnight_study 的快取（沒有才會連證交所）。
限制：未模擬先賣後買資格（含停止過戶前暫停先賣）、券差；漲停鎖死以收盤價再加 3% 不利估計。
用法：.venv\\Scripts\\python.exe gap_study.py --commission-discount 0.3
"""

from __future__ import annotations

import argparse
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from bt2_engine import EngineConfig, Trade, UniverseFilter, load_universe, run_strategy, split_by_date, summarize
from gap_strategies import GapFadeStrategy
from tw_market import CostModel

BASE_DIR = Path(__file__).resolve().parent


def _year_exp(trades: List[Trade]) -> Dict[str, float]:
    by: Dict[str, List[float]] = {}
    for t in trades:
        by.setdefault(t.date[:4], []).append(t.ret_pct)
    return {y: statistics.fmean(v) for y, v in sorted(by.items())}


def main(argv: Optional[List[str]] = None) -> int:
    from overnight_study import fetch_ex_rights, load_ex_cache

    ap = argparse.ArgumentParser(description="開盤跳空策略的正式回測")
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data" / "5m"))
    ap.add_argument("--ex-cache", default=str(BASE_DIR / "data" / "ex_rights_twse.json"))
    ap.add_argument("--commission-discount", type=float, default=0.3)
    ap.add_argument("--notional", type=float, default=190_000.0)
    ap.add_argument("--min-price", type=float, default=10.0)
    ap.add_argument("--max-price", type=float, default=100.0)
    ap.add_argument("--min-prev-volume", type=float, default=5000.0)
    ap.add_argument("--split-frac", type=float, default=0.6)
    a = ap.parse_args(argv)

    uni = load_universe(Path(a.data_dir))
    uf = UniverseFilter(a.min_price, a.max_price, a.min_prev_volume, 0.0)
    days = [d for sym, ds in uni.items() if not sym.startswith("00") for d in ds if uf.passes(d)]
    if not days:
        print("[錯誤] 沒有可用資料")
        return 1
    dates = sorted({d.date for d in days})
    split = dates[int(len(dates) * a.split_frac)]
    ex_map = load_ex_cache(Path(a.ex_cache))
    if ex_map is None:
        ex_map = fetch_ex_rights(date.fromisoformat(dates[0]), date.fromisoformat(dates[-1]), Path(a.ex_cache))

    def cfg(slip: float) -> EngineConfig:
        return EngineConfig(notional=a.notional, time_exit="13:30",
                            cost=CostModel(commission_discount=a.commission_discount, slippage_ticks=slip))

    print("=" * 120)
    print(f"資料：{len(days):,} 個「個股×交易日」、{dates[0]} ～ {dates[-1]}（{len(dates)} 天）｜樣本內 < {split} ≤ 樣本外"
          f"｜手續費 {a.commission_discount * 10:g} 折＋當沖稅 0.15%｜收盤集合競價出場")
    print("期望% = 每筆淨報酬（已扣成本）佔部位比例；日t = 以每日損益計算的 t 值；每天筆數 = 平均每個交易日有幾筆")
    print("=" * 120)
    head = (f"  {'設定':<30}{'筆數':>6}{'每天':>6}{'勝率':>6}{'期望%':>8}{'樣本內%':>9}{'樣本外%':>9}{'樣本外日t':>9}"
            f"{'最差%':>8}{'鎖死':>5}  {'各年期望%'}")
    print(head)

    def run(label: str, strat: GapFadeStrategy, slip: float) -> None:
        trades = run_strategy(strat, days, cfg(slip))
        if not trades:
            print(f"  {label:<30}{0:>6}")
            return
        ins, oos = split_by_date(trades, split)
        m, mi, mo = summarize(trades), summarize(ins), summarize(oos)
        n_days = len({t.date for t in trades})
        yrs = "  ".join(f"{y}:{v:+.2f}" for y, v in _year_exp(trades).items())
        locked = sum(1 for t in trades if "鎖死" in t.exit_reason)
        print(f"  {label:<30}{m['n']:>6}{m['n'] / len(dates):>6.1f}{m['win_rate']:>6.0%}{m['expectancy_pct']:>8.3f}"
              f"{mi.get('expectancy_pct', float('nan')):>9.3f}{mo.get('expectancy_pct', float('nan')):>9.3f}"
              f"{mo.get('t_stat_daily', float('nan')):>9.2f}{min(t.ret_pct for t in trades):>8.1f}{locked:>5}  {yrs}")

    print("\n【對照】每天所有標的都在開盤放空、收盤回補（不看跳空）")
    run("全部放空，開盤後滑 1 檔", GapFadeStrategy(min_gap=-1.0, ex_map=ex_map, name="all_short"), 1.0)

    print("\n【跳空大漲做空】門檻 × 進場假設（不設停損）")
    for g in (0.02, 0.03, 0.04):
        for slip, tag in ((0.0, "集合競價"), (1.0, "開盤後滑1檔"), (1.5, "開盤後滑1.5檔")):
            es = 0.0 if slip == 0.0 else None
            run(f"跳空≥{g * 100:g}%，{tag}", GapFadeStrategy(min_gap=g, ex_map=ex_map, entry_slip_ticks=es), slip)

    print("\n【跳空大漲做空】加停損（門檻 3%，開盤後滑 1 檔）")
    for sp in (0.02, 0.04):
        run(f"跳空≥3%，停損開盤上方 {sp * 100:g}%", GapFadeStrategy(min_gap=0.03, stop_pct=sp, ex_map=ex_map), 1.0)

    print("\n【對照】跳空大跌做多（開盤後滑 1 檔）")
    for g in (0.02, 0.03, 0.04):
        run(f"跳空大跌≥{g * 100:g}%做多", GapFadeStrategy(min_gap=g, direction="down", ex_map=ex_map), 1.0)

    print("\n判讀：門檻 2/3/4% 都要為正、樣本外每筆期望 > 0 且日 t ≥ 2，並且明顯優於「全部放空」對照組，才算有優勢。")
    print("限制：未模擬先賣後買資格（含停止過戶前暫停先賣）與券差；股票池是今天的名單（存活者偏差）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

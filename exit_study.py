#!/usr/bin/env python3
"""
出場規則比較 (exit_study.py)
==========================================================================
同一組進場訊號，換不同出場規則，比較扣成本後的期望值。

  1. 進場：orb（開盤 5 分鐘區間突破＋RVOL 選股，初始停損 = 14 日 ATR × 10%）
           vwap（你現行的 strategy_core 訊號，初始停損 = 訊號 K 低點／前高）
  2. 出場：exit_rules.PRESETS 裡的每一組＋分批出場組合
  3. 依「樣本內」每筆期望值挑出最佳出場，再看它在「樣本外」的表現
  4. MFE／MAE 分析：進場後 N 根內最大有利／不利幅度（R），用來判斷停損停利該放多遠

使用範例（Windows PowerShell，於專案資料夾）：
  .venv\\Scripts\\python.exe exit_study.py --synthetic
  .venv\\Scripts\\python.exe exit_study.py --data-dir data\\5m --commission-discount 0.28 --export out_exits

純運算與讀檔，不含任何下單功能。
"""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backtest_v2 import HEADER, _fmt_num, _fmt_pct, _row, _split_date
from bt2_engine import EngineConfig, Trade, UniverseFilter, export_trades, load_universe, split_by_date, summarize, tag_top_rvol
import random

from bt2_engine import RandomTimingStrategy, run_strategy
from bt2_exit_strategies import ExitWrappedStrategy, cfg_for, excursion_stats, run_exit, run_scale_out
from bt2_strategies import OrbStrategy, VwapCoreStrategy
from exit_rules import PRESETS, ExitProfile
from strategy_core import StrategyParams
from tw_market import CostModel

SCALE_OUTS: Dict[str, Tuple[str, List[Tuple[float, ExitProfile]]]] = {
    "scale_2r_trail": (
        "分批：一半 2R 停利、一半保本＋吊燈停損抱到收盤",
        [(0.5, PRESETS["target_2r"]),
         (0.5, replace(PRESETS["chandelier_3"], name="be_chandelier", breakeven_r=1.0))],
    ),
    "scale_1r_eod": (
        "分批：一半 1R 停利、一半到 1R 後保本抱到收盤",
        [(0.5, ExitProfile("target_1r", target_r=1.0)), (0.5, PRESETS["breakeven_1r"])],
    ),
}


def _entry(name: str, side: str, orb_atr_frac: float):
    allow_long = side in ("long", "both")
    allow_short = side in ("short", "both")
    if name == "orb":
        return OrbStrategy(stop_mode="atr", atr_frac=orb_atr_frac, target_r=None, allow_short=allow_short)
    if name == "vwap":
        return VwapCoreStrategy("push", allow_long=allow_long, allow_short=allow_short, params=StrategyParams())
    raise ValueError(name)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="出場規則比較（同進場、不同出場）")
    ap.add_argument("--data-dir")
    ap.add_argument("--synthetic", action="store_true", help="用隨機漫步假資料試跑（任何出場都不該穩定賺錢）")
    ap.add_argument("--symbols")
    ap.add_argument("--entries", default="orb,vwap", help="orb,vwap")
    ap.add_argument("--exits", default="all", help="all 或逗號分隔的出場名稱：" + ",".join(list(PRESETS) + list(SCALE_OUTS)))
    ap.add_argument("--side", choices=["long", "short", "both"], default="both")
    ap.add_argument("--commission-discount", type=float, default=1.0)
    ap.add_argument("--tax-rate", type=float, default=0.0015)
    ap.add_argument("--slippage-ticks", type=float, default=1.0)
    ap.add_argument("--notional", type=float, default=190_000.0)
    ap.add_argument("--orb-top-n", type=int, default=20)
    ap.add_argument("--orb-min-rvol", type=float, default=1.0)
    ap.add_argument("--orb-atr-frac", type=float, default=0.10, help="ORB 初始停損 = 14 日 ATR × 此值")
    ap.add_argument("--no-universe-filter", action="store_true")
    ap.add_argument("--split-frac", type=float, default=0.6)
    ap.add_argument("--intrabar", choices=["ohlc_path", "pessimistic"], default="ohlc_path",
                    help="同一根 K 棒同時碰到停損與停利時：依紅黑 K 推估，或一律當作先停損（較保守）")
    ap.add_argument("--limit-fill", choices=["through", "touch"], default="through",
                    help="限價停利成交條件：through=要穿過停利價 1 檔（預設）｜touch=碰到就成交")
    ap.add_argument("--export")
    a = ap.parse_args(argv)

    if a.synthetic:
        from make_synthetic_data import generate
        data_dir = Path(tempfile.mkdtemp(prefix="exit_synth_"))
        generate(data_dir)
        print(f"[假資料] 隨機漫步資料：{data_dir}（任何出場規則都不該穩定賺錢）\n")
    elif a.data_dir:
        data_dir = Path(a.data_dir)
    else:
        ap.error("請指定 --data-dir，或用 --synthetic 先試跑")
        return 2

    symbols = [s for s in (a.symbols or "").split(",") if s.strip()] or None
    universe = load_universe(data_dir, symbols)
    all_days = [d for ds in universe.values() for d in ds]
    if not all_days:
        print(f"[錯誤] {data_dir} 沒有可用資料")
        return 1
    uf = UniverseFilter(enabled=not a.no_universe_filter)
    eligible = [d for d in all_days if uf.passes(d)]
    tag_top_rvol(universe, tag="orb_selected", at_time="09:00", top_n=a.orb_top_n,
                 min_rvol=a.orb_min_rvol, day_filter=uf.passes)
    split = _split_date(eligible, a.split_frac)
    day_index = {(d.symbol, d.date): d for d in all_days}
    cfg = EngineConfig(notional=a.notional,
                       cost=CostModel(commission_discount=a.commission_discount, day_trade_tax_rate=a.tax_rate,
                                      slippage_ticks=a.slippage_ticks),
                       intrabar_model=a.intrabar, limit_fill=a.limit_fill)

    exit_names = list(PRESETS) + list(SCALE_OUTS) if a.exits == "all" else [x.strip() for x in a.exits.split(",") if x.strip()]
    print("=" * 110)
    print(f"資料 {len(universe)} 檔｜通過盤前選股 {len(eligible)} 檔日｜樣本切分："
          f"{'樣本內 < ' + split + ' ≤ 樣本外' if split else '不切分'}｜比較 {len(exit_names)} 種出場")
    print("=" * 110)

    summary_rows = []
    for ename in [e.strip() for e in a.entries.split(",") if e.strip()]:
        base = _entry(ename, a.side, a.orb_atr_frac)
        days = all_days if ename == "orb" else eligible
        print(f"\n######## 進場：{ename} ########")
        results: List[Tuple[str, str, Dict, Dict, Dict, List[Trade]]] = []
        for xn in exit_names:
            if xn == "fixed_1pct" and ename != "vwap":
                continue   # 「完全照推播」只適用 VWAP 進場
            if xn in SCALE_OUTS:
                desc, legs = SCALE_OUTS[xn]
                trades = run_scale_out(base, legs, days, cfg, xn)
            elif xn in PRESETS:
                desc = PRESETS[xn].desc
                trades = run_exit(base, PRESETS[xn], days, cfg)
            else:
                print(f"[略過] 未知出場 {xn}")
                continue
            ins, oos = split_by_date(trades, split)
            results.append((xn, desc, summarize(trades), summarize(ins), summarize(oos), trades))

        ranked = sorted(results, key=lambda r: r[3].get("expectancy_pct", -math.inf) if r[3].get("n") else -math.inf,
                        reverse=True)
        print("\n依「樣本內」每筆期望報酬率（期望%）排序（只能用樣本內挑，樣本外只用來驗證）：")
        print(HEADER.replace("區間  ", "出場  "))
        for xn, desc, m_all, m_in, m_oos, _ in ranked:
            print(f"  ▸ {xn}：{desc}")
            print(_row("樣本內", m_in))
            if split:
                print(_row("樣本外", m_oos))
            summary_rows.append((ename, xn, m_all, m_in, m_oos))

        if ranked and ranked[0][3].get("n"):
            best = ranked[0]
            print(f"\n  ★ 樣本內最佳：{best[0]}，樣本外每筆期望 {best[4].get('expectancy_pct', float('nan')):.3f}%"
                  f"（每日損益 t 值 {_fmt_num(best[4].get('t_stat_daily'))}，{best[4].get('n', 0)} 筆、"
                  f"{best[4].get('n_days', 0)} 個交易日）")
            print(f"    注意：這是從 {len(ranked)} 種出場裡挑出來的，樣本內數字含有運氣成分；"
                  f"請以樣本外為準，樣本外 < 30 筆不下結論。")

        # MFE／MAE：用「只有初始停損、抱到收盤」的交易
        eod = next((r for r in results if r[0] == "eod"), None)
        if eod and eod[5]:
            ex = excursion_stats(eod[5], day_index)
            # 隨機進場對照：同日、同檔、同方向、同停損規則，只把進場時間打亂
            rng = random.Random(7)
            wrapped = ExitWrappedStrategy(base, PRESETS["eod"])
            sched: Dict = {}
            for t in eod[5]:
                dd = day_index.get((t.symbol, t.date))
                if dd is None:
                    continue
                cands = [j for j, c in enumerate(dd.candles) if base.entry_start <= c.time <= base.entry_end and j >= 1]
                if cands:
                    sched.setdefault((t.symbol, t.date), []).append((rng.choice(cands), t.side))
            rnd_tr = run_strategy(RandomTimingStrategy(wrapped, sched), [day_index[k] for k in sched],
                                  cfg_for(PRESETS["eod"], cfg))
            ex_rnd = excursion_stats(rnd_tr, day_index)
            print("\n  進場後最大有利（MFE）／最大不利（MAE），以初始風險 R 計：")
            print(f"    {'期間':<8}{'筆數':>6}{'平均MFE':>9}{'平均MAE':>9}{'MFE/MAE':>9}{'到過1R':>8}{'到過2R':>8}{'到過3R':>8}{'跌破-1R':>9}")
            rows = [(h, ex.get(h), f"{h} 根內" if h != "收盤" else "到收盤") for h in ("3", "6", "12", "24", "收盤")]
            rows += [(h, ex_rnd.get(h), f"隨機{h}根" if h != "收盤" else "隨機到收盤") for h in ("6", "收盤")]
            for h, m, label in rows:
                if not m:
                    continue
                print(f"    {label:<8}{m['n']:>6}{m['avg_mfe_r']:>9.2f}{m['avg_mae_r']:>9.2f}{_fmt_num(m['edge_ratio']):>9}"
                      f"{_fmt_pct(m['p_mfe_1r'], 0):>8}{_fmt_pct(m['p_mfe_2r'], 0):>8}{_fmt_pct(m['p_mfe_3r'], 0):>8}"
                      f"{_fmt_pct(m['p_mae_1r'], 0):>9}")
            print("    讀法：拿你的訊號跟「隨機」那兩列比，不要跟 1 比——進場滑價與很小的 R 會讓隨機進場的 MFE/MAE 也小於 1。"
                  "訊號的 MFE/MAE 明顯高於隨機，才代表進場有方向性；若到過 2R 的比例高、實際停利卻都在 1R 前，代表出場太早。")

        if a.export and ranked:
            export_trades(Path(a.export) / f"trades_{ename}_{ranked[0][0]}.csv", ranked[0][5])

    if a.export and summary_rows:
        out = Path(a.export) / "exit_summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = ["n", "win_rate", "avg_win", "avg_loss", "payoff", "be_win_rate", "expectancy", "expectancy_pct",
                "cost_per_trade", "pf", "total_net", "max_dd", "t_stat", "n_days", "t_stat_daily"]
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["entry", "exit", "segment"] + keys)
            for ename, xn, m_all, m_in, m_oos in summary_rows:
                for seg, m in (("all", m_all), ("in_sample", m_in), ("out_of_sample", m_oos)):
                    if m.get("n"):
                        w.writerow([ename, xn, seg] + [m.get(k) for k in keys])
        print(f"\n已輸出到 {a.export}")
    print("\n提醒：歷史回測不保證未來；出場參數請只看樣本內調整。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
台股當沖回測 v2 (backtest_v2.py)
==========================================================================
回答一個問題：「扣掉真實成本、滑價、用下一根成交之後，這個策略到底有沒有正期望值？」

輸出重點：
  - 勝率、平均賺／平均賠、盈虧比、打平所需勝率、每筆期望值（元與 %）、獲利因子、最大回撤、t 值
  - 樣本內／樣本外分開看（參數只能看樣本內調，樣本外用來驗證）
  - 隨機進場對照組：同一天、同一檔、同方向、同出場規則，只把進場時間打亂
    → 如果你的訊號贏不了隨機進場，代表「進場訊號」本身沒有優勢

使用範例（Windows PowerShell，於專案資料夾）：
  # 先用假資料確認程式沒問題（隨機漫步，所有策略都應該小賠）
  .venv\\Scripts\\python.exe backtest_v2.py --synthetic

  # 用 fetch_data_fubon.py 抓好的真實資料回測（手續費 2.8 折、滑價 1 檔）
  .venv\\Scripts\\python.exe backtest_v2.py --data-dir data\\5m --commission-discount 0.28 --slippage-ticks 1

  # 對照「舊版假設」（訊號 K 收盤成交、零滑價）差多少
  .venv\\Scripts\\python.exe backtest_v2.py --data-dir data\\5m --compare-original

純運算與讀檔，不含任何下單功能。
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from bt2_engine import (
    DayData, EngineConfig, Trade, UniverseFilter, apply_daily_loss_cap, breakdown, export_trades, load_universe,
    random_benchmark, run_strategy, split_by_date, summarize, tag_top_rvol,
)
from bt2_strategies import STRATEGY_HELP, build_strategy
from strategy_core import StrategyParams
from tw_market import CostModel

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass


def _fmt_money(x: float) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:,.0f}"


def _fmt_pct(x: Optional[float], digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    return f"{x * 100:.{digits}f}%"


def _fmt_num(x: Optional[float], digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


HEADER = (
    f"  {'區間':<6}{'筆數':>6}{'勝率':>8}{'平均賺':>9}{'平均賠':>9}{'盈虧比':>7}{'打平勝率':>9}"
    f"{'每筆期望':>9}{'期望%':>8}{'每筆成本':>9}{'PF':>6}{'累計淨損益':>11}{'最大回撤':>10}{'t值':>7}{'日t值':>7}"
)


def _row(label: str, m: Dict[str, float]) -> str:
    if not m or m.get("n", 0) == 0:
        return f"  {label:<6}{0:>6}  （無交易）"
    return (
        f"  {label:<6}{m['n']:>6}{_fmt_pct(m['win_rate']):>8}{_fmt_money(m['avg_win']):>9}"
        f"{_fmt_money(-m['avg_loss']):>9}{_fmt_num(m['payoff']):>7}{_fmt_pct(m['be_win_rate']):>9}"
        f"{_fmt_money(m['expectancy']):>9}{m['expectancy_pct']:>7.3f}%{_fmt_money(m['cost_per_trade']):>9}"
        f"{_fmt_num(m['pf']):>6}{_fmt_money(m['total_net']):>11}{_fmt_money(m['max_dd']):>10}"
        f"{_fmt_num(m['t_stat']):>7}{_fmt_num(m.get('t_stat_daily')):>7}"
    )


def _verdict(oos: Dict[str, float], beat_random: Optional[float]) -> str:
    n = oos.get("n", 0)
    if n < 30:
        return f"樣本外只有 {n} 筆（< 30），無法下結論；請拉長回測期間或增加標的。"
    exp = oos["expectancy"]
    t = oos.get("t_stat_daily", oos["t_stat"])   # 以每日損益計算，避免同日多筆交易高估顯著性
    if exp <= 0:
        return "樣本外每筆期望值 ≤ 0：扣完成本後沒有優勢，不建議實單。"
    if t < 2:
        return f"樣本外期望值為正但（以每日損益計算的）t 值 {t:.2f} < 2，可能只是運氣，建議再累積資料或先模擬單。"
    if beat_random is not None and beat_random < 2:
        return f"樣本外為正，但跟隨機進場的差異 t 值只有 {beat_random:.2f}，可能是出場規則或行情帶來的，進場訊號本身優勢不明確。"
    return "樣本外期望值為正、統計上顯著且贏過隨機進場：可考慮以最小部位實測，並持續追蹤。"


def _split_date(days: Sequence[DayData], frac: float) -> Optional[str]:
    dates = sorted({d.date for d in days})
    if len(dates) < 10 or not (0 < frac < 1):
        return None
    return dates[int(len(dates) * frac)]


def _print_breakdowns(trades: List[Trade]) -> None:
    for title, key in (
        ("依出場原因", lambda t: t.exit_reason),
        ("依多空", lambda t: "做多" if t.side == "LONG" else "做空"),
        ("依訊號", lambda t: t.label),
    ):
        groups = breakdown(trades, key)
        if len(groups) <= 1 and title != "依出場原因":
            continue
        print(f"    {title}：")
        for k, m in groups.items():
            print(
                f"      {k:<16} {m['n']:>5} 筆｜勝率 {_fmt_pct(m['win_rate'])}｜"
                f"每筆期望 {_fmt_money(m['expectancy'])} 元｜累計 {_fmt_money(m['total_net'])} 元"
            )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="台股當沖回測 v2（真實成本、下一根成交、樣本外、隨機對照）")
    src = ap.add_argument_group("資料")
    src.add_argument("--data-dir", help="5 分 K CSV 資料夾（fetch_data_fubon.py 產出）")
    src.add_argument("--symbols", help="只測這些代號，逗號分隔")
    src.add_argument("--synthetic", action="store_true", help="用隨機漫步假資料檢查程式（應全部小賠）")

    cost = ap.add_argument_group("成本與成交")
    cost.add_argument("--commission-discount", type=float, default=1.0, help="手續費折數，2.8 折填 0.28（預設 1.0 不打折）")
    cost.add_argument("--tax-rate", type=float, default=0.0015, help="當沖證交稅（預設 0.0015；2028 年後若恢復請改 0.003）")
    cost.add_argument("--slippage-ticks", type=float, default=1.0, help="市價／觸價成交的不利滑價檔數（預設 1）")
    cost.add_argument("--notional", type=float, default=190_000.0, help="每筆固定金額（預設 19 萬）")
    cost.add_argument("--fill-mode", choices=["next_open", "signal_close"], default="next_open",
                      help="next_open=下一根開盤成交（實盤）；signal_close=訊號 K 收盤成交（舊版假設）")
    cost.add_argument("--time-exit", default="13:15", help="此 K 棒收盤強制出場（預設 13:15，收在 13:20）")
    cost.add_argument("--max-trades-day", type=int, default=1, help="每檔每日最多進場次數")
    cost.add_argument("--limit-fill", choices=["through", "touch"], default="through",
                      help="限價停利成交條件：through=要穿過停利價 1 檔（預設，較保守）｜touch=碰到就成交（舊版假設）")

    uni = ap.add_argument_group("盤前選股（只用開盤前已知資訊）")
    uni.add_argument("--no-universe-filter", action="store_true", help="不套用盤前選股條件")
    uni.add_argument("--min-price", type=float, default=20.0)
    uni.add_argument("--max-price", type=float, default=40.0)
    uni.add_argument("--min-prev-volume", type=float, default=20_000.0, help="前一日量下限（富邦分 K 單位為張）")
    uni.add_argument("--min-avg-range", type=float, default=3.5, help="前 20 日平均日振幅下限 %%")

    st = ap.add_argument_group("策略")
    st.add_argument("--strategies", default="vwap_push,vwap_v3,vwap_trail,orb",
                    help="逗號分隔：" + "、".join(STRATEGY_HELP))
    st.add_argument("--side", choices=["long", "short", "both"], default="both")
    st.add_argument("--tp-pct", type=float, default=1.0, help="vwap_push 停利 %%（預設 1.0，同推播）")
    st.add_argument("--sl-pct", type=float, default=None, help="改用固定 %% 停損（預設用訊號 K 低點）")
    st.add_argument("--vwap-min-rvol", type=float, default=None, help="VWAP 策略進場時 RVOL 下限（例如 1.5）")
    st.add_argument("--orb-top-n", type=int, default=20, help="ORB 每天挑 RVOL 前 N 名")
    st.add_argument("--orb-min-rvol", type=float, default=1.0, help="ORB 第一根 5 分 K 的 RVOL 下限（1.0 = 100%%）")
    st.add_argument("--orb-stop", choices=["atr", "range"], default="atr", help="ORB 停損：ATR×比例 或 開盤區間另一端")
    st.add_argument("--orb-atr-frac", type=float, default=0.10)
    st.add_argument("--orb-target-r", type=float, default=None, help="ORB 停利 R 倍數（預設不設，收盤前出場）")
    st.add_argument("--orb-expire", default="11:00", help="ORB 觸價單有效到幾點")

    ev = ap.add_argument_group("驗證與輸出")
    ev.add_argument("--split-frac", type=float, default=0.6, help="前 60%% 交易日為樣本內，其餘為樣本外")
    ev.add_argument("--daily-loss-cap", type=float, default=10_000.0,
                    help="單日虧損停手模擬上限（元，預設 10000；<=0 停用）")
    ev.add_argument("--random-runs", type=int, default=200, help="隨機進場對照次數（0=不跑）")
    ev.add_argument("--compare-original", action="store_true", help="另跑一次舊版假設（收盤成交、零滑價）對照")
    ev.add_argument("--export", help="輸出交易明細 CSV 的資料夾")
    a = ap.parse_args(argv)

    # ---------- 載入資料 ----------
    if a.synthetic:
        from make_synthetic_data import generate
        tmp = Path(tempfile.mkdtemp(prefix="bt2_synth_"))
        generate(tmp)
        data_dir = tmp
        print(f"[假資料] 已產生隨機漫步資料於 {tmp}（任何策略都不該在這份資料上穩定賺錢）\n")
    elif a.data_dir:
        data_dir = Path(a.data_dir)
    else:
        ap.error("請指定 --data-dir，或用 --synthetic 先試跑")
        return 2

    symbols = [s for s in (a.symbols or "").split(",") if s.strip()] or None
    universe = load_universe(data_dir, symbols)
    all_days = [d for days in universe.values() for d in days]
    if not all_days:
        print(f"[錯誤] {data_dir} 沒有可用資料")
        return 1

    uf = UniverseFilter(a.min_price, a.max_price, a.min_prev_volume, a.min_avg_range,
                        enabled=not a.no_universe_filter)
    eligible = [d for d in all_days if uf.passes(d)]
    n_tagged = tag_top_rvol(universe, tag="orb_selected", at_time="09:00", top_n=a.orb_top_n,
                            min_rvol=a.orb_min_rvol, day_filter=uf.passes)
    split = _split_date(eligible, a.split_frac)
    day_index = {(d.symbol, d.date): d for d in all_days}

    dates = sorted({d.date for d in all_days})
    cm = CostModel(commission_discount=a.commission_discount, day_trade_tax_rate=a.tax_rate,
                   slippage_ticks=a.slippage_ticks)
    cfg = EngineConfig(notional=a.notional, cost=cm, fill_mode=a.fill_mode, time_exit=a.time_exit,
                       max_trades_per_day=a.max_trades_day, limit_fill=a.limit_fill)

    print("=" * 110)
    print(f"資料：{len(universe)} 檔、{dates[0]} ～ {dates[-1]}（{len(dates)} 個交易日）｜"
          f"通過盤前選股 {len(eligible)} 檔日｜ORB 入選 {n_tagged} 檔日")
    print(f"成本：手續費 0.1425%×{a.commission_discount:g} 折（最低 20 元）＋當沖稅 {a.tax_rate * 100:.2f}%"
          f"｜來回約 {cm.round_trip_rate() * 100:.3f}%＋滑價 {a.slippage_ticks:g} 檔×2"
          f"｜成交：{'下一根開盤' if a.fill_mode == 'next_open' else '訊號 K 收盤（舊版假設）'}")
    print(f"樣本切分：{'樣本內 < ' + split + ' ≤ 樣本外' if split else '資料太少，不切分'}")
    print("=" * 110)

    allow_long = a.side in ("long", "both")
    allow_short = a.side in ("short", "both")
    names = [s.strip() for s in a.strategies.split(",") if s.strip()]
    summary_rows = []

    for name in names:
        if name.startswith("vwap"):
            strat = build_strategy(name, allow_long=allow_long, allow_short=allow_short, tp_pct=a.tp_pct,
                                   sl_pct=a.sl_pct, min_rvol=a.vwap_min_rvol, params=StrategyParams())
        elif name == "orb":
            strat = build_strategy(name, stop_mode=a.orb_stop, atr_frac=a.orb_atr_frac,
                                   target_r=a.orb_target_r, allow_short=allow_short,
                                   entry_expire=a.orb_expire)
        else:
            print(f"[略過] 未知策略 {name}")
            continue

        days_for = eligible if name.startswith("vwap") else all_days  # ORB 已用 day_filter 標記
        trades = run_strategy(strat, days_for, cfg)
        ins, oos = split_by_date(trades, split)
        m_all, m_in, m_oos = summarize(trades), summarize(ins), summarize(oos)

        print(f"\n【{name}】{STRATEGY_HELP.get(name, '')}")
        print(HEADER)
        print(_row("全部", m_all))
        if split:
            print(_row("樣本內", m_in))
            print(_row("樣本外", m_oos))

        if a.compare_original and name.startswith("vwap"):
            cfg_orig = EngineConfig(notional=a.notional,
                                    cost=CostModel(commission_discount=a.commission_discount,
                                                   day_trade_tax_rate=a.tax_rate, slippage_ticks=0.0),
                                    fill_mode="signal_close", time_exit=a.time_exit,
                                    max_trades_per_day=a.max_trades_day, limit_fill="touch")
            m_orig = summarize(run_strategy(strat, days_for, cfg_orig))
            print(_row("舊假設", m_orig) + "   ← 訊號K收盤成交＋零滑價（舊版回測的假設）")

        beat = None
        if a.random_runs > 0 and trades:
            rnd = random_benchmark(strat, trades, day_index, cfg, runs=a.random_runs)
            if rnd and m_all.get("n", 0) > 1:
                rnd_mean = statistics.fmean(rnd)
                rnd_sd = statistics.pstdev(rnd)
                se_actual = m_all.get("se_expectancy_daily", float("nan"))   # 以每日損益估計，避免同日交易相關造成高估
                if math.isnan(se_actual):
                    se_actual = statistics.stdev([t.net for t in trades]) / math.sqrt(len(trades))
                diff = m_all["expectancy"] - rnd_mean
                beat = diff / math.sqrt(se_actual ** 2 + rnd_sd ** 2) if (se_actual > 0 or rnd_sd > 0) else 0.0
                print(f"  隨機進場對照（{len(rnd)} 次，同日同檔同方向同出場、只打亂進場時間）："
                      f"每筆期望值 {_fmt_money(rnd_mean)} 元｜訊號比隨機每筆多 {_fmt_money(diff)} 元"
                      f"（差異 t 值 {beat:.2f}；≥ 2 才算訊號有優勢）")

        if trades:
            _print_breakdowns(trades)
            if m_all.get("n"):
                print(f"    平均最大有利 {m_all['avg_mfe']:.2f}%｜平均最大不利 {m_all['avg_mae']:.2f}%"
                      f"｜平均 R 倍數 {_fmt_num(m_all['avg_r'])}")
                print(f"    目標指標（全樣本）：每日 {_fmt_num(m_all['avg_trades_per_day'], 2)} 筆｜"
                      f"賺錢日 {_fmt_pct(m_all['win_day_rate'])}（{int(m_all['n_days'])} 天）｜"
                      f"賺錢月 {_fmt_pct(m_all['win_month_rate'])}（{int(m_all['n_months'])} 個月）")
                if split and m_oos.get("n"):
                    print(f"    目標指標（樣本外）：每日 {_fmt_num(m_oos['avg_trades_per_day'], 2)} 筆｜"
                          f"賺錢日 {_fmt_pct(m_oos['win_day_rate'])}（{int(m_oos['n_days'])} 天）｜"
                          f"賺錢月 {_fmt_pct(m_oos['win_month_rate'])}（{int(m_oos['n_months'])} 個月）")
                if a.daily_loss_cap > 0:
                    capped, hit_days = apply_daily_loss_cap(trades, a.daily_loss_cap)
                    mc = summarize(capped)
                    print(f"    單日 -{_fmt_money(a.daily_loss_cap)} 停手模擬（全樣本）："
                          f"保留 {mc['n']}/{m_all['n']} 筆｜觸發 {hit_days} 天｜"
                          f"累計淨損益 {_fmt_money(mc['total_net'])} 元｜最大回撤 {_fmt_money(mc['max_dd'])} 元")
        print(f"  ➜ 判讀：{_verdict(m_oos if split else m_all, beat)}")

        summary_rows.append((name, m_all, m_in, m_oos, beat))
        if a.export:
            export_trades(Path(a.export) / f"trades_{name}.csv", trades)

    if a.export and summary_rows:
        out = Path(a.export) / "summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = ["n", "win_rate", "avg_win", "avg_loss", "payoff", "be_win_rate", "expectancy",
                "expectancy_pct", "cost_per_trade", "pf", "total_net", "max_dd", "t_stat", "n_days",
                "avg_trades_per_day", "win_day_rate", "n_months", "win_month_rate", "t_stat_daily"]
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["strategy", "segment"] + keys + ["beat_random"])
            for name, m_all, m_in, m_oos, beat in summary_rows:
                for seg, m in (("all", m_all), ("in_sample", m_in), ("out_of_sample", m_oos)):
                    if m.get("n"):
                        w.writerow([name, seg] + [m.get(k) for k in keys] + [beat])
        print(f"\n已輸出明細與彙總到 {a.export}")

    print("\n提醒：這是歷史回測，不保證未來績效；參數請只看「樣本內」調整，樣本外只用來驗證。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

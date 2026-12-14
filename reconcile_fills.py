#!/usr/bin/env python3
"""
實盤當沖對帳 (reconcile_fills.py)
==========================================================================
讀 fetch_fills_fubon.py 抓下來的成交紀錄（logs/fills_fubon.csv），回答：
  1. 我實際做了幾趟當沖？勝率、平均賺／賠、盈虧比、打平勝率、每趟期望值是多少？（已扣手續費與證交稅）
  2. 有沒有守住自己的紀律？（單筆停損、單日熔斷、單趟部位上限）
  3. 跟監控推播（logs/signals_*.csv）對齊：推播後多久才成交？成交價比推播價差幾檔？
     → 這兩個數字就是回測該用的延遲與滑價。

配對方式：同一天、同一檔，依成交時間累計部位；部位從 0 變成非 0 開始一趟，回到 0 結束一趟。
  - 先買後賣＝多單、先賣後買＝空單；部位反向穿越 0 時拆成兩趟。
  - 收盤仍未沖銷的股數記在 residual（留倉，不算當沖）；整天只有買或只有賣不算一趟。
  - 零股（不足 1000 股）不能當沖，略過不計。
  - 同一趟多次進出時用加權平均價計算。

成本：手續費 0.1425% × 折數（每邊最低 20 元）；證交稅只課賣出那一邊：
  個股當沖 0.15%（減半優惠到 2027-12-31）、ETF 0.1%、債券 ETF 0%。

純讀檔與計算，不連線、不下單。
用法（Windows PowerShell，於專案資料夾）：
  .venv\\Scripts\\python.exe reconcile_fills.py --commission-discount 0.3 --since 2026-11-01
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
COMMISSION_RATE = 0.001425
MIN_COMMISSION = 20


# ---------------------------------------------------------------------------
# 資料結構
# ---------------------------------------------------------------------------


@dataclass
class Trip:
    date: str
    symbol: str
    side: str                 # LONG | SHORT
    entry_time: str           # HH:MM:SS（第一筆成交）
    exit_time: str            # HH:MM:SS（最後一筆沖銷成交）
    shares: int               # 已沖銷股數
    entry_avg: float
    exit_avg: float
    residual: int = 0         # 收盤未沖銷股數（留倉）
    n_fills: int = 0
    commission: int = 0
    tax: int = 0
    net: float = 0.0
    signal_type: str = ""
    signal_time: str = ""
    delay_s: Optional[int] = None
    signal_price: Optional[float] = None
    slip_pct: Optional[float] = None
    slip_ticks: Optional[float] = None

    @property
    def sign(self) -> int:
        return 1 if self.side == "LONG" else -1

    @property
    def gross(self) -> float:
        return (self.exit_avg - self.entry_avg) * self.shares * self.sign

    @property
    def notional(self) -> float:
        return self.entry_avg * self.shares


# ---------------------------------------------------------------------------
# 台股規則
# ---------------------------------------------------------------------------


def tick_size(price: float) -> float:
    for upper, tick in ((10.0, 0.01), (50.0, 0.05), (100.0, 0.10), (500.0, 0.50), (1000.0, 1.00)):
        if price < upper:
            return tick
    return 5.00


def is_etf(symbol: str) -> bool:
    return symbol.startswith("00")


def tax_rate(symbol: str, stock_rate: float = 0.0015) -> float:
    if is_etf(symbol):
        return 0.0 if symbol.upper().endswith("B") else 0.001
    return stock_rate


def _floor(x: float) -> int:
    return math.floor(x + 1e-9)


def commission(notional: float, discount: float) -> int:
    return max(MIN_COMMISSION, _floor(notional * COMMISSION_RATE * discount))


# ---------------------------------------------------------------------------
# 配對成一趟一趟
# ---------------------------------------------------------------------------


def build_trips(fill_rows: Iterable[Dict[str, str]]) -> Tuple[List[Trip], int]:
    """回傳 (各趟交易, 略過的零股筆數)。"""
    groups: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in fill_rows:
        groups[(r["date"], r["stock_no"])].append(r)

    trips: List[Trip] = []
    skipped = 0
    for (d, sym), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["filled_time"])
        pos = 0
        cur: Optional[dict] = None
        for r in rows:
            qty = int(float(r["filled_qty"]))
            if qty <= 0 or qty % 1000:
                skipped += 1
                continue
            px = float(r["filled_price"])
            t = r["filled_time"][:8]
            sgn = 1 if r["buy_sell"] == "Buy" else -1
            remain = qty
            while remain > 0:
                if pos == 0:
                    cur = dict(side="LONG" if sgn > 0 else "SHORT", entry_time=t, exit_time=t,
                               eq=0, ev=0.0, xq=0, xv=0.0, n=0)
                assert cur is not None
                cur["n"] += 1
                if pos == 0 or (pos > 0) == (sgn > 0):
                    cur["eq"] += remain
                    cur["ev"] += px * remain
                    pos += sgn * remain
                    remain = 0
                else:
                    close = min(remain, abs(pos))
                    cur["xq"] += close
                    cur["xv"] += px * close
                    cur["exit_time"] = t
                    pos += sgn * close
                    remain -= close
                    if pos == 0:
                        trips.append(_finish(d, sym, cur, residual=0))
                        cur = None
        if cur is not None and cur["xq"] > 0:
            trips.append(_finish(d, sym, cur, residual=abs(pos)))
    return trips, skipped


def _finish(d: str, sym: str, cur: dict, *, residual: int) -> Trip:
    return Trip(date=d, symbol=sym, side=cur["side"], entry_time=cur["entry_time"], exit_time=cur["exit_time"],
                shares=cur["xq"], entry_avg=cur["ev"] / cur["eq"], exit_avg=cur["xv"] / cur["xq"],
                residual=residual, n_fills=cur["n"])


def apply_costs(trip: Trip, *, commission_discount: float, stock_tax: float = 0.0015) -> Trip:
    entry_n = trip.entry_avg * trip.shares
    exit_n = trip.exit_avg * trip.shares
    trip.commission = commission(entry_n, commission_discount) + commission(exit_n, commission_discount)
    sell_n = exit_n if trip.side == "LONG" else entry_n
    trip.tax = _floor(sell_n * tax_rate(trip.symbol, stock_tax))
    trip.net = trip.gross - trip.commission - trip.tax
    return trip


# ---------------------------------------------------------------------------
# 對齊推播
# ---------------------------------------------------------------------------


def _secs(hhmmss: str) -> int:
    h, m, s = hhmmss[:8].split(":")
    return int(h) * 3600 + int(m) * 60 + int(float(s))


def align_signal(trip: Trip, signals: Sequence[Dict[str, str]], *, window_min: int = 30) -> Trip:
    """找同日、同檔、同方向、在進場前 window_min 分鐘內的最後一筆推播，算延遲與滑價（正值＝對你不利）。"""
    entry_s = _secs(trip.entry_time)
    best: Optional[Tuple[int, Dict[str, str]]] = None
    for s in signals:
        la = s.get("logged_at", "")
        if la[:10] != trip.date or s.get("symbol") != trip.symbol or s.get("direction") != trip.side:
            continue
        sig_s = _secs(la[11:19])
        if sig_s > entry_s or entry_s - sig_s > window_min * 60:
            continue
        if best is None or sig_s > best[0]:
            best = (sig_s, s)
    if best is None:
        return trip
    sig_s, s = best
    close = float(s["close"])
    trip.signal_type = s.get("signal_type", "")
    trip.signal_time = s["logged_at"][11:19]
    trip.delay_s = entry_s - sig_s
    trip.signal_price = close
    diff = (trip.entry_avg - close) * trip.sign
    trip.slip_pct = diff / close * 100.0
    trip.slip_ticks = diff / tick_size(close)
    return trip


def signal_category(date: str, signal_type: str, first_signal_date: Optional[str]) -> str:
    if not first_signal_date or date < first_signal_date:
        return "推播紀錄之前"
    return "有對應推播" if signal_type else "無對應推播"


# ---------------------------------------------------------------------------
# 統計
# ---------------------------------------------------------------------------


def summarize(trips: Sequence[Trip], *, max_loss: float, daily_limit: float,
              entry_start: str = "09:20") -> Dict[str, float]:
    n = len(trips)
    if n == 0:
        return {"n": 0}
    nets = [t.net for t in trips]
    wins = [x for x in nets if x > 0]
    losses = [-x for x in nets if x <= 0]
    avg_win = statistics.fmean(wins) if wins else 0.0
    avg_loss = statistics.fmean(losses) if losses else 0.0
    by_day: Dict[str, float] = defaultdict(float)
    for t in trips:
        by_day[t.date] += t.net
    slips = [t.slip_ticks for t in trips if t.slip_ticks is not None]
    delays = [t.delay_s for t in trips if t.delay_s is not None]
    return {
        "n": n,
        "win_rate": len(wins) / n,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": avg_win / avg_loss if avg_loss > 0 else float("inf"),
        "be_win_rate": avg_loss / (avg_win + avg_loss) if (avg_win + avg_loss) > 0 else float("nan"),
        "expectancy": statistics.fmean(nets),
        "total_net": sum(nets),
        "pf": sum(wins) / sum(losses) if losses and sum(losses) > 0 else float("inf"),
        "max_loss": min(nets),
        "trade_limit_breaches": sum(1 for x in nets if x < -max_loss),
        "daily_limit_breaches": sum(1 for v in by_day.values() if v < -daily_limit),
        "early_entries": sum(1 for t in trips if t.entry_time[:5] < entry_start),
        "days": len(by_day),
        "median_notional": statistics.median(t.notional for t in trips),
        "max_notional": max(t.notional for t in trips),
        "n_aligned": len(slips),
        "avg_slip_ticks": statistics.fmean(slips) if slips else float("nan"),
        "median_delay_s": statistics.median(delays) if delays else float("nan"),
    }


# ---------------------------------------------------------------------------
# 讀檔與報表
# ---------------------------------------------------------------------------


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_signals(logs_dir: Path) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for p in sorted(logs_dir.glob("signals_*.csv")):
        out.extend(load_csv(p))
    return out


def export_trips(path: Path, trips: Sequence[Trip]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [f.name for f in fields(Trip)] + ["gross", "notional"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in trips:
            d = asdict(t)
            d["gross"] = round(t.gross, 1)
            d["notional"] = round(t.notional)
            for k in ("entry_avg", "exit_avg", "net", "slip_pct", "slip_ticks"):
                if isinstance(d.get(k), float):
                    d[k] = round(d[k], 4)
            w.writerow([d.get(c) for c in cols])


def _pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.0f}%"


def _num(x: float, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    return f"{x:,.{nd}f}"


HEADER = f"  {'區間':<14}{'趟數':>5}{'勝率':>6}{'平均賺':>9}{'平均賠':>9}{'盈虧比':>7}{'打平勝率':>8}{'每趟期望':>9}{'淨損益':>10}"


def _row(label: str, m: Dict[str, float]) -> str:
    if not m.get("n"):
        return f"  {label:<14}{0:>5}"
    return (f"  {label:<14}{m['n']:>5}{_pct(m['win_rate']):>6}{_num(m['avg_win']):>9}{_num(m['avg_loss']):>9}"
            f"{_num(m['payoff'], 2):>7}{_pct(m['be_win_rate']):>8}{_num(m['expectancy']):>9}{_num(m['total_net']):>10}")


def _group(trips: Sequence[Trip], key: Callable[[Trip], str]) -> Dict[str, List[Trip]]:
    g: Dict[str, List[Trip]] = defaultdict(list)
    for t in trips:
        g[key(t)].append(t)
    return dict(sorted(g.items()))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="實盤當沖對帳（唯讀計算）")
    ap.add_argument("--fills", default=str(BASE_DIR / "logs" / "fills_fubon.csv"))
    ap.add_argument("--signals-dir", default=str(BASE_DIR / "logs"))
    ap.add_argument("--since", help="只看此日（含）之後，YYYY-MM-DD")
    ap.add_argument("--until", help="只看此日（含）之前，YYYY-MM-DD")
    ap.add_argument("--commission-discount", type=float,
                    default=float(os.getenv("COMMISSION_DISCOUNT", "1.0") or 1.0), help="手續費折數，3 折填 0.3")
    ap.add_argument("--stock-tax", type=float, default=0.0015, help="個股當沖證交稅（2028 年後若恢復請改 0.003）")
    ap.add_argument("--window-min", type=int, default=30, help="推播與進場最多相隔幾分鐘才算對應")
    ap.add_argument("--max-loss", type=float, default=3500, help="單筆停損上限（元）")
    ap.add_argument("--daily-limit", type=float, default=10000, help="單日熔斷（元）")
    ap.add_argument("--max-notional", type=float, default=400000, help="單趟部位上限（元）")
    ap.add_argument("--entry-start", default="09:20", help="早盤觀察期結束時間，之前進場算違規（HH:MM）")
    ap.add_argument("--export", default=str(BASE_DIR / "logs" / "trips_fubon.csv"))
    a = ap.parse_args(argv)

    fills_path = Path(a.fills)
    if not fills_path.exists():
        print(f"[錯誤] 找不到 {fills_path}，請先執行 fetch_fills_fubon.py")
        return 1
    in_range = lambda d: (not a.since or d >= a.since) and (not a.until or d <= a.until)  # noqa: E731
    trips, skipped = build_trips(r for r in load_csv(fills_path) if in_range(r.get("date", "")))
    signals = load_signals(Path(a.signals_dir))
    first_sig = min((s["logged_at"][:10] for s in signals if s.get("logged_at")), default=None)
    for t in trips:
        apply_costs(t, commission_discount=a.commission_discount, stock_tax=a.stock_tax)
        align_signal(t, signals, window_min=a.window_min)
    if not trips:
        print("[結果] 指定期間沒有當沖交易")
        return 0

    kw = dict(max_loss=a.max_loss, daily_limit=a.daily_limit, entry_start=a.entry_start)
    m = summarize(trips, **kw)
    print("=" * 96)
    print(f"實盤當沖對帳｜{trips[0].date} ~ {trips[-1].date}｜{m['n']} 趟、{m['days']} 個交易日｜"
          f"手續費 {a.commission_discount * 10:g} 折｜略過零股 {skipped} 筆")
    print("=" * 96)
    print(HEADER)
    print(_row("全部", m))
    print("\n依月份：")
    for k, ts in _group(trips, lambda t: t.date[:7]).items():
        print(_row(k, summarize(ts, **kw)))
    print("\n依標的類型：")
    for k, ts in _group(trips, lambda t: "ETF" if is_etf(t.symbol) else "個股").items():
        print(_row(k, summarize(ts, **kw)))
    print("\n依方向：")
    for k, ts in _group(trips, lambda t: "多單" if t.side == "LONG" else "空單").items():
        print(_row(k, summarize(ts, **kw)))
    print(f"\n依推播（推播紀錄從 {first_sig or '—'} 開始）：")
    for k, ts in _group(trips, lambda t: signal_category(t.date, t.signal_type, first_sig)).items():
        print(_row(k, summarize(ts, **kw)))

    print("\n紀律檢查：")
    print(f"  單筆虧損超過 {a.max_loss:,.0f} 元：{m['trade_limit_breaches']} 趟｜"
          f"單日虧損超過 {a.daily_limit:,.0f} 元：{m['daily_limit_breaches']} 天｜"
          f"單趟部位超過 {a.max_notional:,.0f} 元：{sum(1 for t in trips if t.notional > a.max_notional)} 趟｜"
          f"{a.entry_start} 前進場：{m['early_entries']} 趟")
    print(f"  單趟部位：中位數 {_num(m['median_notional'])} 元、最大 {_num(m['max_notional'])} 元｜"
          f"最大單筆虧損 {_num(m['max_loss'])} 元｜有留倉未沖銷 {sum(1 for t in trips if t.residual)} 趟")

    aligned = [t for t in trips if t.slip_ticks is not None]
    print(f"\n推播 → 實際進場（{len(aligned)} 趟對得上推播）：")
    if aligned:
        print(f"  延遲：中位數 {statistics.median(t.delay_s for t in aligned):.0f} 秒，"
              f"最長 {max(t.delay_s for t in aligned):.0f} 秒")
        print(f"  滑價：平均 {statistics.fmean(t.slip_ticks for t in aligned):+.2f} 檔"
              f"（{statistics.fmean(t.slip_pct for t in aligned):+.3f}%），正值＝成交價比推播價差")
        for t in aligned:
            print(f"    {t.date} {t.symbol:>6} {t.side:<5} 推播 {t.signal_time} {t.signal_price:.2f}｜"
                  f"進場 {t.entry_time} {t.entry_avg:.2f}｜{t.slip_ticks:+.1f} 檔｜{t.signal_type}")

    print("\n虧損最大的 5 趟：")
    for t in sorted(trips, key=lambda t: t.net)[:5]:
        print(f"  {t.date} {t.symbol:>6} {t.side:<5} {t.shares // 1000:>3} 張｜{t.entry_time}→{t.exit_time}｜"
              f"{t.entry_avg:.2f}→{t.exit_avg:.2f}｜部位 {t.notional:,.0f}｜淨 {t.net:,.0f}")

    export_trips(Path(a.export), trips)
    print(f"\n明細已輸出：{a.export}")
    print("注意：手續費以折數估算（未含退佣時點差異）；同一趟多次進出用平均價，與券商逐筆計算可能有幾元差距。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

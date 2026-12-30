#!/usr/bin/env python3
"""
下載高流動性、一般型（排除正二 L / 反一 R / 債券 B / 非投等債 D）台股 ETF 的近半年 1 分 K 資料。
純行情查詢（historical.candles，不含任何下單功能），輸出至 data/1m/{代號}.csv（gitignored）。
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from fetch_data_fubon import _call, _chunks, login_rest_stock

DATA_1M = REPO_ROOT / "data" / "1m"
FIELDS = ["date", "time", "open", "high", "low", "close", "volume", "average", "ref_price"]
ETF_RE = re.compile(r"^00[0-9]{2,4}[A-Z]?$")

# 既有 11 檔一般型 ETF（不論當日量，一律納入以利前後對照）
CORE_ETFS = [
    "00403A", "00405A", "00406A", "0050", "0056",
    "00919", "009816", "00981A", "009828", "00991A", "00992A",
]


def discover_eligible_etfs(min_lots: int = 5000) -> List[Tuple[str, int, str]]:
    r = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=20)
    r.raise_for_status()
    out: Dict[str, Tuple[int, str]] = {}
    for row in r.json():
        code = (row.get("Code") or "").strip().upper()
        if not ETF_RE.fullmatch(code):
            continue
        name = (row.get("Name") or "").strip()
        vol = int((row.get("TradeVolume") or "0").replace(",", "") or 0) // 1000
        cl = float((row.get("ClosingPrice") or "0").replace(",", "") or 0)
        if code.endswith(("L", "R", "B", "D")) or "正2" in name or "反1" in name or "非投" in name:
            continue
        if cl > 0 and (vol >= min_lots or code in CORE_ETFS):
            out[code] = (vol, name)
    for c in CORE_ETFS:
        out.setdefault(c, (0, c))
    return sorted(((c, v, n) for c, (v, n) in out.items()), key=lambda x: (-x[1], x[0]))


def save_csv(path: Path, rows: List[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: Dict[Tuple[str, str], dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                merged[(r["date"], r["time"])] = r
    for r in rows:
        merged[(r["date"], r["time"])] = r
    ordered = sorted(merged.values(), key=lambda x: (x["date"], x["time"]))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ordered)
    return len(ordered)


def fetch_1m_symbol(rest, symbol: str, start: str, end: str, chunk_days: int = 180) -> List[dict]:
    d_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    closes: Dict[str, float] = {}
    for a, b in _chunks(d_start, end, 300):
        for it in _call(lambda a=a, b=b: rest.historical.candles(
            symbol=symbol, **{"from": a, "to": b, "timeframe": "D", "sort": "asc"}
        ), f"{symbol} D {a}"):
            d = str(it.get("date", ""))[:10]
            if d and it.get("close") is not None:
                closes[d] = float(it["close"])
    sorted_days = sorted(closes)
    prev_map: Dict[str, float] = {}
    for idx, d in enumerate(sorted_days):
        if idx > 0:
            prev_map[d] = closes[sorted_days[idx - 1]]

    def lookup_prev(d: str) -> float:
        if d in prev_map:
            return prev_map[d]
        prev = [x for x in sorted_days if x < d]
        return closes[prev[-1]] if prev else 0.0

    rows: List[dict] = []
    for a, b in _chunks(start, end, chunk_days):
        items = _call(lambda a=a, b=b: rest.historical.candles(
            symbol=symbol, **{"from": a, "to": b, "timeframe": "1", "sort": "asc"}
        ), f"{symbol} 1m {a}")
        for it in items:
            ts = str(it.get("date", ""))
            if len(ts) < 16:
                continue
            d, t = ts[:10], ts[11:16]
            c = float(it.get("close") or 0)
            if c <= 0:
                continue
            rows.append({
                "date": d,
                "time": t,
                "open": it.get("open", c),
                "high": it.get("high", c),
                "low": it.get("low", c),
                "close": c,
                "volume": it.get("volume", 0),
                "average": it.get("average", 0),
                "ref_price": lookup_prev(d),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--end", default="2026-12-29")
    ap.add_argument("--min-lots", type=int, default=5000)
    ap.add_argument("--chunk-days", type=int, default=180)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    sdk, rest = login_rest_stock()
    try:
        if args.probe:
            for chunk in (180, 30):
                a = "2026-07-01" if chunk == 180 else "2026-12-01"
                b = "2026-12-29"
                items = _call(lambda a=a, b=b: rest.historical.candles(
                    symbol="0050", **{"from": a, "to": b, "timeframe": "1", "sort": "asc"}
                ), f"probe-{chunk}")
                days = sorted({str(x.get("date", ""))[:10] for x in items})
                print(f"chunk={chunk}d ({a}~{b}): rows={len(items)}, days={len(days)}, span={days[0] if days else None}~{days[-1] if days else None}")
                if days:
                    last_bars = [x for x in items if str(x.get("date", ""))[:10] == days[-1]]
                    print(f"  last_day {days[-1]} bars={len(last_bars)}, first={last_bars[0].get('date')}, last={last_bars[-1].get('date')}")
            return 0

        etfs = discover_eligible_etfs(args.min_lots)
        print(f"將下載 {len(etfs)} 檔一般型 ETF（{args.start} ~ {args.end}，chunk={args.chunk_days}d，min_lots={args.min_lots}）")
        for idx, (sym, vol, name) in enumerate(etfs, 1):
            out = DATA_1M / f"{sym}.csv"
            if args.skip_existing and out.exists() and out.stat().st_size > 1000:
                print(f"  [{idx:>2}/{len(etfs)}] {sym} 已存在，略過")
                continue
            t0 = time.time()
            rows = fetch_1m_symbol(rest, sym, args.start, args.end, chunk_days=args.chunk_days)
            n_tot = save_csv(out, rows)
            n_days = len({r["date"] for r in rows})
            span = f"{rows[0]['date']}~{rows[-1]['date']}" if rows else "無"
            print(f"  [{idx:>2}/{len(etfs)}] {sym:<7} {name:<14} {n_days:>3} 日 {len(rows):>6} 根 ({span}) {time.time()-t0:.1f}s -> 累計 {n_tot}")
    finally:
        for fn in ("logout", "shutdown"):
            try:
                getattr(sdk, fn)()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

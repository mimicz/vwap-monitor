#!/usr/bin/env python3
"""
產生「隨機漫步」假資料 (make_synthetic_data.py)
==========================================================================
用途：檢查回測引擎有沒有偷看未來。
  隨機漫步的價格沒有任何可預測性，所以任何策略在「零成本、零滑價」下，
  平均毛利都應該接近 0；如果某策略在這份資料上穩定賺錢，代表回測程式有 bug。
  加上成本後，每個策略都應該小賠（大約等於成本＋滑價）。

輸出格式與 fetch_data_fubon.py 相同：每檔一個 CSV
  date,time,open,high,low,close,volume,average,ref_price
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import List

from tw_market import round_to_tick


def _trading_days(start: date, n: int) -> List[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _bar_times() -> List[str]:
    times = []
    h, m = 9, 0
    while (h, m) <= (13, 20):
        times.append(f"{h:02d}:{m:02d}")
        m += 5
        if m == 60:
            h, m = h + 1, 0
    return times + ["13:30"]   # 13:30 = 收盤集合競價（富邦分 K 也是這樣呈現）


def generate(out_dir: Path, n_symbols: int = 12, n_days: int = 160, seed: int = 7,
             daily_vol: float = 0.025) -> List[Path]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = _trading_days(date(2026, 3, 2), n_days)
    times = _bar_times()
    minute_sigma = daily_vol / math.sqrt(270)
    paths: List[Path] = []
    for s in range(n_symbols):
        sym = f"9{s:03d}"
        price = rng.uniform(22, 38)
        base_vol = rng.uniform(300, 800)
        prev_close = price
        rows = []
        for d in days:
            day_factor = math.exp(rng.gauss(0, 0.5))
            lp = prev_close * math.exp(rng.gauss(0, 0.01))   # 連續的「真實」價格，觀察值再四捨五入到檔位
            px = round_to_tick(lp)
            cum_pv = cum_v = 0.0
            for k, t in enumerate(times):
                if t == "13:30":   # 收盤集合競價：單一價格
                    lp *= math.exp(rng.gauss(0, minute_sigma))
                    o = h = low = c = round_to_tick(lp)
                    v = base_vol * 2.0 * day_factor * math.exp(rng.gauss(0, 0.3))
                else:
                    u = 1.8 if k < 6 else (1.4 if k >= len(times) - 7 else 1.0)  # U 型波動
                    o = px
                    h = low = o
                    for _ in range(20):   # 每 15 秒一步，價格大多一檔一檔跳
                        lp *= math.exp(rng.gauss(0, minute_sigma * u / 2.0))
                        px = round_to_tick(lp)
                        h, low = max(h, px), min(low, px)
                    c = px
                    v = base_vol * u * day_factor * math.exp(rng.gauss(0, 0.4))
                v = max(1.0, round(v))
                tp = (h + low + c) / 3.0
                cum_pv += tp * v
                cum_v += v
                rows.append([d.isoformat(), t, o, h, low, c, int(v), round(cum_pv / cum_v, 4), prev_close])
                px = c
            prev_close = px
        path = out_dir / f"{sym}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "time", "open", "high", "low", "close", "volume", "average", "ref_price"])
            w.writerows(rows)
        paths.append(path)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description="產生隨機漫步假資料（檢查回測有沒有偷看未來）")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--symbols", type=int, default=12)
    ap.add_argument("--days", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ps = generate(Path(a.out), a.symbols, a.days, a.seed)
    print(f"已產生 {len(ps)} 檔假資料到 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

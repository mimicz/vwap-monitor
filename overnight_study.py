#!/usr/bin/env python3
"""
台股報酬在「盤中」還是「隔夜」產生？(overnight_study.py)
==========================================================================
把每天的報酬拆成兩段：
  隔夜 = 今日開盤 ÷ 昨收（除權息日改用證交所公告的「除權息參考價」）− 1
  盤中 = 今日收盤 ÷ 今日開盤 − 1
當沖只拿得到「盤中」那段；持有過夜的人兩段都拿到。

資料：
  - data/5m/*.csv（fetch_data_fubon.py 產出）：第一根 5 分 K 開盤 = 開盤價、最後一根收盤 = 收盤價、ref_price = 昨收
  - 證交所 TWT49U 除權除息計算結果表（公開資料，會快取在 data/ex_rights_twse.json）
  - 開盤相對參考價跳動超過 ±10.5%（超過漲跌停）一定是分割、減資等事件，該日隔夜報酬不計

用法（Windows PowerShell，於專案資料夾）：
  .venv\\Scripts\\python.exe overnight_study.py
  .venv\\Scripts\\python.exe overnight_study.py --commission-discount 0.3 --export out\\overnight

純讀檔與計算；唯一的網路請求是證交所公開的除權息資料。不連富邦、不下單。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
TWT49U_URL = "https://www.twse.com.tw/exchangeReport/TWT49U"
MARKET_PROXY = "0050"


@dataclass
class DayRet:
    symbol: str
    date: str
    prev_close: float
    open: float
    close: float
    r_on: float          # 隔夜報酬
    r_id: float          # 盤中報酬
    adjusted: bool       # 是否用了除權息參考價
    excluded: bool       # 開盤跳動超過漲跌停（公司事件），不計


# ---------------------------------------------------------------------------
# 除權息參考價
# ---------------------------------------------------------------------------


def parse_roc_date(s: str) -> str:
    m = re.match(r"\s*(\d+)年(\d+)月(\d+)日", s)
    if not m:
        raise ValueError(f"無法解析民國日期：{s}")
    y, mo, d = int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3))
    return f"{y:04d}-{mo:02d}-{d:02d}"


def _num(s: str) -> Optional[float]:
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def parse_twt49u_rows(rows: Iterable[Sequence[str]]) -> Dict[Tuple[str, str], float]:
    """TWT49U 每列：資料日期、股票代號、股票名稱、除權息前收盤價、除權息參考價、…"""
    out: Dict[Tuple[str, str], float] = {}
    for row in rows:
        if len(row) < 5:
            continue
        try:
            d = parse_roc_date(row[0])
        except ValueError:
            continue
        ref = _num(row[4])
        if ref and ref > 0:
            out[(str(row[1]).strip(), d)] = ref
    return out


def load_ex_cache(cache: Path) -> Optional[Dict[Tuple[str, str], float]]:
    """讀回除權息參考價快取（不管當初抓的日期區間）；沒有快取回傳 None。"""
    if not cache.exists():
        return None
    saved = json.loads(cache.read_text(encoding="utf-8"))
    return {tuple(k.split("|")): v for k, v in saved.get("data", {}).items()}  # type: ignore[misc]


def fetch_ex_rights(start: date, end: date, cache: Path, *, months: int = 6) -> Dict[Tuple[str, str], float]:
    """抓證交所除權除息資料（每 6 個月一次，間隔 3 秒），結果快取成 JSON。"""
    key = f"{start:%Y%m%d}_{end:%Y%m%d}"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("range") == key:
            return {tuple(k.split("|")): v for k, v in saved["data"].items()}  # type: ignore[misc]

    try:   # 公司網路常會攔截 HTTPS：改用 Windows 憑證庫（與 fubon_stock_screener.py 相同做法）
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    import requests

    out: Dict[Tuple[str, str], float] = {}
    cur = start
    while cur <= end:
        nxt = min(end, date(cur.year + (cur.month - 1 + months) // 12, (cur.month - 1 + months) % 12 + 1, 1)
                  - timedelta(days=1))
        r = requests.get(TWT49U_URL, params={"startDate": f"{cur:%Y%m%d}", "endDate": f"{nxt:%Y%m%d}",
                                             "response": "json"},
                         timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        payload = r.json()
        if payload.get("stat") != "OK":
            raise RuntimeError(f"證交所除權息資料 {cur}~{nxt} 查詢失敗：{payload.get('stat')}")
        got = parse_twt49u_rows(payload.get("data") or [])
        out.update(got)
        print(f"  除權息資料 {cur} ~ {nxt}：{len(got)} 筆")
        cur = nxt + timedelta(days=1)
        time.sleep(3.0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"range": key, "data": {f"{s}|{d}": v for (s, d), v in out.items()}},
                                ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 拆解每日報酬
# ---------------------------------------------------------------------------


def daily_returns(symbol: str, raw: Dict[str, Tuple[float, list]], ex_map: Dict[Tuple[str, str], float],
                  *, max_gap: float = 0.105) -> List[DayRet]:
    out: List[DayRet] = []
    last_close: Optional[float] = None
    for d in sorted(raw):
        ref, candles = raw[d]
        if not candles:
            continue
        o, c = candles[0].open, candles[-1].close
        adj = ex_map.get((symbol, d))
        prev = adj if adj else (ref if ref and ref > 0 else last_close)
        last_close = c
        if not prev or prev <= 0 or o <= 0:
            continue
        r_on = o / prev - 1.0
        out.append(DayRet(symbol=symbol, date=d, prev_close=prev, open=o, close=c, r_on=r_on,
                          r_id=c / o - 1.0, adjusted=bool(adj), excluded=abs(r_on) > max_gap))
    return out


def equal_weight_series(rows: Iterable[DayRet]) -> List[Tuple[str, float, float]]:
    """每天把所有標的的隔夜、盤中報酬取等權平均 → [(日期, 隔夜, 盤中)]。"""
    by_date: Dict[str, List[DayRet]] = defaultdict(list)
    for r in rows:
        if not r.excluded:
            by_date[r.date].append(r)
    return [(d, statistics.fmean(x.r_on for x in rs), statistics.fmean(x.r_id for x in rs))
            for d, rs in sorted(by_date.items())]


def series_stats(xs: Sequence[float]) -> Dict[str, float]:
    n = len(xs)
    if n == 0:
        return {"n": 0}
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "t": mean / (sd / math.sqrt(n)) if sd > 0 else 0.0,
        "ann": mean * 250,
        "cum_log": sum(math.log(1 + x) for x in xs),
        "pos_rate": sum(1 for x in xs if x > 0) / n,
    }


# ---------------------------------------------------------------------------
# 報表
# ---------------------------------------------------------------------------


HEADER = (f"  {'範圍':<16}{'天數':>6}{'隔夜/日':>9}{'盤中/日':>9}{'隔夜年化':>9}{'盤中年化':>9}"
          f"{'隔夜累計':>9}{'盤中累計':>9}{'隔夜t':>7}{'盤中t':>7}{'隔夜正日':>8}{'盤中正日':>8}")


def _line(label: str, on: Dict[str, float], intra: Dict[str, float]) -> str:
    if not on.get("n"):
        return f"  {label:<16}{0:>6}"
    pct = lambda x: f"{x * 100:+.3f}%"           # noqa: E731
    pct1 = lambda x: f"{x * 100:+.1f}%"          # noqa: E731
    cum = lambda x: f"{(math.exp(x) - 1) * 100:+.0f}%"   # noqa: E731
    return (f"  {label:<16}{on['n']:>6}{pct(on['mean']):>9}{pct(intra['mean']):>9}{pct1(on['ann']):>9}"
            f"{pct1(intra['ann']):>9}{cum(on['cum_log']):>9}{cum(intra['cum_log']):>9}{on['t']:>7.2f}"
            f"{intra['t']:>7.2f}{on['pos_rate'] * 100:>7.0f}%{intra['pos_rate'] * 100:>7.0f}%")


def _report(label: str, series: List[Tuple[str, float, float]]) -> str:
    return _line(label, series_stats([x for _, x, _ in series]), series_stats([y for _, _, y in series]))


def main(argv: Optional[List[str]] = None) -> int:
    from bt2_engine import load_symbol_csv

    ap = argparse.ArgumentParser(description="台股報酬拆解：盤中 vs 隔夜")
    ap.add_argument("--data-dir", default=str(BASE_DIR / "data" / "5m"))
    ap.add_argument("--ex-cache", default=str(BASE_DIR / "data" / "ex_rights_twse.json"))
    ap.add_argument("--no-ex-rights", action="store_true", help="不抓證交所除權息資料（除息日會被算成隔夜下跌）")
    ap.add_argument("--commission-discount", type=float, default=0.3)
    ap.add_argument("--export", help="輸出每日明細的資料夾")
    a = ap.parse_args(argv)

    files = sorted(Path(a.data_dir).glob("*.csv"))
    if not files:
        print(f"[錯誤] {a.data_dir} 沒有資料，請先執行 fetch_data_fubon.py")
        return 1
    raws = {fp.stem.split("_")[0]: load_symbol_csv(fp) for fp in files}
    all_dates = sorted({d for raw in raws.values() for d in raw})
    start, end = date.fromisoformat(all_dates[0]), date.fromisoformat(all_dates[-1])

    ex_map: Dict[Tuple[str, str], float] = {}
    if not a.no_ex_rights:
        print("讀取證交所除權息參考價…")
        ex_map = fetch_ex_rights(start, end, Path(a.ex_cache))

    rows: List[DayRet] = []
    for sym, raw in raws.items():
        rows.extend(daily_returns(sym, raw, ex_map))
    stocks = [r for r in rows if not r.symbol.startswith("00")]
    proxy = [r for r in rows if r.symbol == MARKET_PROXY]

    n_adj = sum(1 for r in rows if r.adjusted)
    n_exc = sum(1 for r in rows if r.excluded)
    print("=" * 110)
    print(f"資料：{len(raws)} 檔、{all_dates[0]} ～ {all_dates[-1]}（{len(all_dates)} 個交易日）｜"
          f"除權息日改用參考價 {n_adj} 筆｜開盤跳動超過漲跌停（分割、減資等）排除 {n_exc} 筆")
    print("隔夜 = 開盤 ÷ 昨收（除權息日用參考價）；盤中 = 收盤 ÷ 開盤；累計 = 期間複利；正日 = 報酬 > 0 的天數比例")
    print("=" * 110)
    print(HEADER)
    stock_series = equal_weight_series(stocks)
    print(_report("個股池（等權）", stock_series))
    if proxy:
        print(_report(f"{MARKET_PROXY}（大盤代表）", equal_weight_series(proxy)))
    print("\n個股池，依年份：")
    by_year: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for item in stock_series:
        by_year[item[0][:4]].append(item)
    for y, s in sorted(by_year.items()):
        print(_report(y, s))

    on_mean = series_stats([x for _, x, _ in stock_series]).get("mean", 0.0)
    rt_stock = 0.001425 * a.commission_discount * 2 + 0.003
    print(f"\n參考：個股「收盤買、隔天開盤賣」一趟成本約 {rt_stock * 100:.3f}%（手續費 {a.commission_discount * 10:g} 折＋證交稅 0.3%），"
          f"個股池平均隔夜報酬 {on_mean * 100:+.3f}%/日。")
    print("注意：股票池是「今天」的名單（存活者偏差），結果偏樂觀；隔夜報酬要長期持有才拿得到，每天進出會被成本吃掉。")

    if a.export:
        out = Path(a.export)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "overnight_daily.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(DayRet.__dataclass_fields__))
            w.writeheader()
            for r in rows:
                w.writerow(asdict(r))
        print(f"\n明細已輸出：{out / 'overnight_daily.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

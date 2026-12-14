#!/usr/bin/env python3
"""
下載富邦歷史 5 分 K 存成本機 CSV (fetch_data_fubon.py)
==========================================================================
- 只呼叫行情查詢（historical.candles），不含任何下單功能。
- 富邦分 K 歷史資料自 2023-05-23 起；每次查詢區間必須小於 1 年；歷史行情限速 60 次／分鐘。
  本程式自動切成 ≤ 180 天一段、每次間隔 1.1 秒，遇到 429 會等 61 秒再重試。
- 查無資料時 API 回 404，視為「該段沒有資料」而不是錯誤。
- 分 K 的成交量單位是「張」，日 K 是「股」；本程式只用日 K 的收盤價當昨收參考價。
- 已有的 CSV 會合併（同日同時間以新資料為準），可重複執行補資料。

輸出：data/5m/{代號}.csv，欄位 date,time,open,high,low,close,volume,average,ref_price

使用範例（Windows PowerShell，於專案資料夾）：
  .venv\\Scripts\\python.exe fetch_data_fubon.py --symbols 2409,3481,2892 --start 2025-01-01 --end 2026-12-10
  .venv\\Scripts\\python.exe fetch_data_fubon.py --symbols-file pool.txt --start 2025-01-01 --end 2026-12-10

  # 用證交所盤前名單產生較寬的股票池（股價 15～50、昨量 ≥ 1 萬張），存成 pool.txt 再下載
  .venv\\Scripts\\python.exe fetch_data_fubon.py --make-pool pool.txt --pool-min-price 15 --pool-max-price 50 --pool-min-volume 10000
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

EARLIEST_MINUTE_DATE = "2023-05-23"
CHUNK_DAYS = 180
REQUEST_GAP_SEC = 1.1
FIELDS = ["date", "time", "open", "high", "low", "close", "volume", "average", "ref_price"]


def _status(exc: Exception) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    if code is None:
        resp = getattr(exc, "response", None)
        code = getattr(resp, "status_code", None)
    if code is None:
        msg = str(exc)
        for c in (404, 429, 400, 500, 502, 503):
            if str(c) in msg:
                return c
    return code


def _call(fn, label: str, max_retries: int = 4) -> List[dict]:
    """呼叫一次歷史行情；404 回空清單，429 等 61 秒重試，其他暫時錯誤指數退避。"""
    for attempt in range(max_retries + 1):
        try:
            resp = fn()
            time.sleep(REQUEST_GAP_SEC)
            if isinstance(resp, dict):
                return list(resp.get("data") or [])
            data = getattr(resp, "data", None)
            return list(data or [])
        except Exception as exc:  # noqa: BLE001
            code = _status(exc)
            if code == 404:
                time.sleep(REQUEST_GAP_SEC)
                return []
            if attempt >= max_retries or code in (400, 401, 403):
                raise
            wait = 61.0 if code == 429 else 2.0 * (2 ** attempt)
            print(f"  [{label}] 暫時失敗（HTTP {code}）：{exc}；{wait:.0f} 秒後重試")
            time.sleep(wait)
    return []


def _chunks(start: str, end: str, days: int = CHUNK_DAYS) -> List[Tuple[str, str]]:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    out = []
    while s <= e:
        ce = min(e, s + timedelta(days=days - 1))
        out.append((s.strftime("%Y-%m-%d"), ce.strftime("%Y-%m-%d")))
        s = ce + timedelta(days=1)
    return out


def login_rest_stock():
    """登入富邦並回傳 (sdk, rest_stock)。帳密與憑證從 .env 讀取。"""
    from fubon_neo.sdk import FubonSDK

    fid = os.getenv("FUBON_ID", "").strip()
    pw = os.getenv("FUBON_PASSWORD", "").strip()
    cert = os.getenv("FUBON_CERT_PATH", "").strip()
    cert_pw = os.getenv("FUBON_CERT_PASSWORD", "").strip()
    if not all([fid, pw, cert, cert_pw]):
        raise RuntimeError("請先在 .env 設定 FUBON_ID / FUBON_PASSWORD / FUBON_CERT_PATH / FUBON_CERT_PASSWORD")
    if not Path(cert).exists():
        raise FileNotFoundError(f"找不到富邦憑證檔案：{cert}")

    sdk = None
    for attempt in range(3):
        try:
            sdk = FubonSDK()
            break
        except Exception as exc:  # noqa: BLE001
            if attempt < 2:
                print(f"[富邦連線] 初始化失敗（{exc}），2 秒後重試")
                time.sleep(2.0)
                continue
            raise
    res = sdk.login(fid, pw, cert, cert_pw)
    if not getattr(res, "is_success", False):
        raise RuntimeError(f"富邦 API 登入失敗：{res}")
    for attempt in range(3):
        try:
            sdk.init_realtime()
            break
        except Exception as exc:  # noqa: BLE001
            if attempt < 2:
                print(f"[富邦連線] 行情初始化失敗（{exc}），2 秒後重試")
                time.sleep(2.0)
                continue
            raise
    return sdk, sdk.marketdata.rest_client.stock


def fetch_symbol(rest_stock: Any, symbol: str, start: str, end: str) -> List[dict]:
    start = max(start, EARLIEST_MINUTE_DATE)
    # 1) 日 K：取每日收盤價當「隔日昨收參考價」（往前多抓 30 天）
    d_start = (datetime.strptime(start, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
    closes: Dict[str, float] = {}
    for a, b in _chunks(d_start, end, 300):
        for it in _call(lambda: rest_stock.historical.candles(
                **{"symbol": symbol, "from": a, "to": b, "timeframe": "D", "sort": "asc"}), f"{symbol} 日K {a}"):
            d = str(it.get("date", ""))[:10]
            if d and it.get("close") is not None:
                closes[d] = float(it["close"])
    sorted_days = sorted(closes)

    def prev_close(d: str) -> float:
        prev = [x for x in sorted_days if x < d]
        return closes[prev[-1]] if prev else 0.0

    # 2) 5 分 K
    rows: List[dict] = []
    for a, b in _chunks(start, end):
        items = _call(lambda: rest_stock.historical.candles(
            **{"symbol": symbol, "from": a, "to": b, "timeframe": "5", "sort": "asc"}), f"{symbol} 5分K {a}")
        for it in items:
            ts = str(it.get("date", ""))
            if len(ts) < 16:
                continue
            d, t = ts[:10], ts[11:16]
            c = float(it.get("close") or 0)
            if c <= 0:
                continue
            rows.append({
                "date": d, "time": t,
                "open": float(it.get("open") or c), "high": float(it.get("high") or c),
                "low": float(it.get("low") or c), "close": c,
                "volume": float(it.get("volume") or 0), "average": float(it.get("average") or 0),
                "ref_price": prev_close(d),
            })
        print(f"  {symbol} {a} ~ {b}：{len(items)} 根")
    return rows


def merge_save(path: Path, new_rows: List[dict]) -> int:
    merged: Dict[Tuple[str, str], dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                merged[(r["date"], r["time"])] = r
    for r in new_rows:
        merged[(r["date"], r["time"])] = r
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(merged):
            w.writerow({c: merged[k].get(c, "") for c in FIELDS})
    return len(merged)


def make_pool(out: Path, min_price: float, max_price: float, min_volume: int) -> int:
    """用 fubon_stock_screener.run_premarket_screen（證交所 OpenAPI）產生股票池。"""
    from fubon_stock_screener import ScreenerConfig, run_premarket_screen

    cfg = ScreenerConfig(min_price=min_price, max_price=max_price, min_prev_volume_lots=min_volume)
    cands = run_premarket_screen(cfg)
    out.write_text("\n".join(c.symbol for c in cands) + "\n", encoding="utf-8")
    print(f"已寫入 {len(cands)} 檔到 {out}（注意：這是「今天」的名單，回測較早期間會有存活者偏差）")
    return len(cands)


def main() -> int:
    ap = argparse.ArgumentParser(description="下載富邦歷史 5 分 K 到本機 CSV（只查行情，不下單）")
    ap.add_argument("--symbols", help="代號，逗號分隔")
    ap.add_argument("--symbols-file", help="一行一個代號的文字檔")
    ap.add_argument("--start", default=EARLIEST_MINUTE_DATE)
    ap.add_argument("--end", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--out", default="data/5m")
    ap.add_argument("--make-pool", help="只產生股票池檔案（例如 pool.txt）後結束")
    ap.add_argument("--pool-min-price", type=float, default=15.0)
    ap.add_argument("--pool-max-price", type=float, default=50.0)
    ap.add_argument("--pool-min-volume", type=int, default=10_000, help="昨量下限（張）")
    a = ap.parse_args()

    if a.make_pool:
        make_pool(Path(a.make_pool), a.pool_min_price, a.pool_max_price, a.pool_min_volume)
        return 0

    symbols: List[str] = []
    if a.symbols:
        symbols += [s.strip() for s in a.symbols.split(",") if s.strip()]
    if a.symbols_file:
        symbols += [ln.strip() for ln in Path(a.symbols_file).read_text(encoding="utf-8-sig").splitlines()
                    if ln.strip() and not ln.startswith("#")]
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        ap.error("請用 --symbols 或 --symbols-file 指定代號")

    n_req = len(symbols) * (len(_chunks(max(a.start, EARLIEST_MINUTE_DATE), a.end)) + 2)
    print(f"共 {len(symbols)} 檔，預估 {n_req} 次查詢（約 {n_req * REQUEST_GAP_SEC / 60:.1f} 分鐘）")

    sdk, rest_stock = login_rest_stock()
    try:
        for k, sym in enumerate(symbols, 1):
            print(f"[{k}/{len(symbols)}] {sym}")
            try:
                rows = fetch_symbol(rest_stock, sym, a.start, a.end)
            except Exception as exc:  # noqa: BLE001
                print(f"  [略過] {sym} 下載失敗：{exc}")
                continue
            total = merge_save(Path(a.out) / f"{sym}.csv", rows)
            print(f"  已存 {Path(a.out) / (sym + '.csv')}（共 {total} 根）")
    finally:
        for fn in ("logout", "shutdown"):
            try:
                getattr(sdk, fn)()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
富邦新一代 API 歷史成交紀錄抓取（唯讀）(fetch_fills_fubon.py)
==========================================================================
用途：
  - 用 sdk.stock.filled_history 抓自己的歷史成交（每次最多 30 天，自動分段），
    存成 logs/fills_fubon.csv，供盤後對帳：配對當沖來回、算實際勝率／盈虧比、
    跟 logs/signals_*.csv 對齊算出「推播 → 實際成交」的延遲與滑價。
  - 選用 --with-realized：另存一份 sdk.accounting.realized_gains_and_loses 快照（只能拿來交叉核對，
    該 API 不能指定日期、文件也沒寫涵蓋哪段期間）。

安全邊界：
  - 只呼叫查詢函式，不含任何下單、改單、刪單或條件單功能。
  - 帳密與憑證只從本機 .env 讀取；輸出檔不含帳號與分公司代號（logs/ 已被 .gitignore 排除）。

用法（Windows PowerShell，於專案資料夾；建議收盤後執行）：
  .venv\\Scripts\\python.exe fetch_fills_fubon.py                         # 從今天往回逐段查，連續 3 段沒資料就停
  .venv\\Scripts\\python.exe fetch_fills_fubon.py --start 2026-06-01      # 指定起訖（不會提早停）
  .venv\\Scripts\\python.exe fetch_fills_fubon.py --with-realized --dump-raw

注意：成交紀錄不含手續費與證交稅，對帳時請用自己的實際費率計算；filled_qty 單位是「股」。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import date, datetime, timedelta
from datetime import time as dtime
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = BASE_DIR / "logs" / "fills_fubon.csv"
SPAN_DAYS = 30   # 富邦文件：SDK v2.1.1 起每次查詢最多 30 天

FILL_COLUMNS = [
    "date", "filled_time", "stock_no", "buy_sell", "order_type",
    "filled_price", "filled_avg_price", "filled_qty", "order_no", "filled_no",
]
REALIZED_COLUMNS = [
    "date", "stock_no", "buy_sell", "order_type", "filled_qty", "filled_price",
    "realized_profit", "realized_loss", "realized_pnl",
]

QueryResult = Tuple[bool, Optional[List[Any]], str]


# ---------------------------------------------------------------------------
# 純函式（有單元測試）
# ---------------------------------------------------------------------------


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def windows_forward(start: date, end: date, span_days: int = SPAN_DAYS) -> List[Tuple[str, str]]:
    """把 [start, end] 切成每段最多 span_days 天（含頭尾）的查詢區間，由舊到新。"""
    out: List[Tuple[str, str]] = []
    cur = start
    while cur <= end:
        stop = min(end, cur + timedelta(days=span_days - 1))
        out.append((_ymd(cur), _ymd(stop)))
        cur = stop + timedelta(days=1)
    return out


def windows_backward(end: date, span_days: int = SPAN_DAYS) -> Iterator[Tuple[str, str]]:
    """從 end 往回無限產生不重疊的查詢區間（由新到舊），由呼叫端決定何時停。"""
    stop = end
    while True:
        start = stop - timedelta(days=span_days - 1)
        yield _ymd(start), _ymd(stop)
        stop = start - timedelta(days=1)


def enum_name(value: Any) -> str:
    """SDK 列舉（例如 'BSAction.Buy'）取最後一段；None 回傳空字串。"""
    if value is None:
        return ""
    return str(value).split(".")[-1].strip()


def _norm_date(value: Any) -> str:
    s = str(value or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s.replace("/", "-")


def _num(value: Any, cast: Callable[[Any], Any]) -> Any:
    try:
        return cast(value) if value not in (None, "") else ""
    except (TypeError, ValueError):
        return ""


def fill_to_row(obj: Any) -> Dict[str, Any]:
    """把 SDK 的 FilledData 轉成 CSV 一列（刻意不保留帳號與分公司代號）。"""
    g = lambda k: getattr(obj, k, None)  # noqa: E731
    return {
        "date": _norm_date(g("date")),
        "filled_time": str(g("filled_time") or ""),
        "stock_no": str(g("stock_no") or ""),
        "buy_sell": enum_name(g("buy_sell")),
        "order_type": enum_name(g("order_type")),
        "filled_price": _num(g("filled_price"), float),
        "filled_avg_price": _num(g("filled_avg_price"), float),
        "filled_qty": _num(g("filled_qty"), int),
        "order_no": str(g("order_no") or ""),
        "filled_no": str(g("filled_no") or ""),
    }


def realized_to_row(obj: Any) -> Dict[str, Any]:
    """把已實現損益明細轉成 CSV 一列；realized_pnl = 獲利 − 虧損。"""
    g = lambda k: getattr(obj, k, None)  # noqa: E731
    profit = _num(g("realized_profit"), int) or 0
    loss = _num(g("realized_loss"), int) or 0
    return {
        "date": _norm_date(g("date")),
        "stock_no": str(g("stock_no") or ""),
        "buy_sell": enum_name(g("buy_sell")),
        "order_type": enum_name(g("order_type")),
        "filled_qty": _num(g("filled_qty"), int),
        "filled_price": _num(g("filled_price"), float),
        "realized_profit": profit,
        "realized_loss": loss,
        "realized_pnl": profit - loss,
    }


def _row_key(r: Dict[str, Any]) -> Tuple[str, str, str, str]:
    return (str(r.get("date", "")), str(r.get("order_no", "")), str(r.get("filled_no", "")), str(r.get("stock_no", "")))


def merge_rows(existing: Iterable[Dict[str, Any]], new: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """依（日期, 委託書號, 成交序號, 代號）去重合併，新資料覆蓋舊資料；依日期、成交時間排序。"""
    merged: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for r in list(existing) + list(new):
        merged[_row_key(r)] = r
    return sorted(merged.values(), key=lambda r: (str(r.get("date", "")), str(r.get("filled_time", "")),
                                                   str(r.get("filled_no", ""))))


def read_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str] = FILL_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def collect_fills(
    query_fn: Callable[[str, str], QueryResult],
    windows: Iterable[Tuple[str, str]],
    *,
    stop_after_empty: Optional[int],
    pause_fn: Callable[[float], None] = time.sleep,
    pause_s: float = 0.5,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    逐段呼叫 query_fn(起日, 迄日) -> (成功?, 資料列表, 訊息)。
    stop_after_empty=N：連續 N 段沒資料（含查詢失敗）就停（往回探測用）；None：每段都查。
    回傳 (成交列, 過程紀錄)。
    """
    rows: List[Dict[str, Any]] = []
    notes: List[str] = []
    empty_streak = 0
    for start, end in windows:
        ok, items, msg = query_fn(start, end)
        if not ok:
            notes.append(f"{start}~{end} 查詢失敗：{msg}")
            empty_streak += 1
        elif items:
            rows.extend(fill_to_row(x) for x in items)
            notes.append(f"{start}~{end} 成交 {len(items)} 筆")
            empty_streak = 0
        else:
            notes.append(f"{start}~{end} 無成交")
            empty_streak += 1
        if stop_after_empty is not None and empty_streak >= stop_after_empty:
            break
        pause_fn(pause_s)
    return rows, notes


def pick_stock_account(accounts: Sequence[Any], suffix: Optional[str] = None) -> Optional[Any]:
    """挑證券帳戶（排除期貨帳戶）；給 suffix 時挑帳號結尾相符者。"""
    cands = [a for a in accounts if enum_name(getattr(a, "account_type", "stock")).lower() in ("stock", "")]
    if suffix:
        cands = [a for a in cands if str(getattr(a, "account", "")).endswith(suffix)]
    return cands[0] if cands else None


def mask_account(account: Any) -> str:
    s = str(account or "")
    return "*" * max(0, len(s) - 3) + s[-3:]


def is_market_hours(now: datetime) -> bool:
    return now.weekday() < 5 and dtime(8, 30) <= now.time() < dtime(13, 35)


# ---------------------------------------------------------------------------
# 與富邦連線（唯讀查詢）
# ---------------------------------------------------------------------------


def _public_fields(obj: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            v = getattr(obj, k)
        except Exception:  # noqa: BLE001
            continue
        if callable(v):
            continue
        out[k] = mask_account(v) if k == "account" else v
    return out


def _login() -> Any:
    from fubon_neo.sdk import FubonSDK

    need = ["FUBON_ID", "FUBON_PASSWORD", "FUBON_CERT_PATH", "FUBON_CERT_PASSWORD"]
    missing = [k for k in need if not os.getenv(k)]
    if missing:
        raise RuntimeError(f".env 缺少設定：{', '.join(missing)}")
    if not Path(os.environ["FUBON_CERT_PATH"]).exists():
        raise FileNotFoundError("找不到 FUBON_CERT_PATH 指定的憑證檔")

    sdk = None
    for attempt in range(3):
        try:
            sdk = FubonSDK()
            break
        except Exception as exc:  # noqa: BLE001
            if "IO error" in str(exc) and attempt < 2:
                time.sleep(2.0)
                continue
            raise
    res = sdk.login(os.environ["FUBON_ID"], os.environ["FUBON_PASSWORD"],
                    os.environ["FUBON_CERT_PATH"], os.environ["FUBON_CERT_PASSWORD"])
    if not getattr(res, "is_success", False):
        raise RuntimeError(f"富邦 API 登入失敗：{getattr(res, 'message', res)}")
    return sdk, list(getattr(res, "data", None) or [])


def _close(sdk: Any) -> None:
    for fn in ("logout", "shutdown"):
        try:
            getattr(sdk, fn)()
        except Exception:  # noqa: BLE001
            pass


def _parse_day(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="富邦歷史成交紀錄抓取（唯讀，不下單）")
    ap.add_argument("--start", help="起日 YYYY-MM-DD（不填則從 --end 往回逐段探測）")
    ap.add_argument("--end", help="迄日 YYYY-MM-DD（預設今天）")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="輸出 CSV（重複執行會合併去重）")
    ap.add_argument("--stop-after-empty", type=int, default=3, help="往回探測時，連續幾段沒資料就停（預設 3）")
    ap.add_argument("--max-windows", type=int, default=40, help="往回探測最多幾段（每段 30 天，預設 40 ≈ 3.3 年）")
    ap.add_argument("--account-suffix", help="有多個證券帳戶時，指定帳號末幾碼")
    ap.add_argument("--with-realized", action="store_true", help="另存已實現損益快照（僅供交叉核對）")
    ap.add_argument("--dump-raw", action="store_true", help="印出第一筆原始欄位（帳號遮罩）以核對欄位")
    a = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(BASE_DIR / ".env")
    except ImportError:
        pass

    now = datetime.now(TZ_TAIPEI)
    if is_market_hours(now.replace(tzinfo=None)):
        print("[提醒] 目前是盤中時段。不確定同帳號重複登入是否會影響正在執行的監控程式，建議收盤後再跑。")

    end = _parse_day(a.end) if a.end else now.date()
    if a.start:
        windows: Iterable[Tuple[str, str]] = windows_forward(_parse_day(a.start), end)
        stop_after: Optional[int] = None
    else:
        windows = islice(windows_backward(end), a.max_windows)
        stop_after = a.stop_after_empty

    sdk, accounts = _login()
    try:
        acc = pick_stock_account(accounts, a.account_suffix)
        if acc is None:
            print(f"[錯誤] 找不到證券帳戶（登入回傳 {len(accounts)} 個帳戶）")
            return 1
        print(f"[帳戶] 使用 {mask_account(getattr(acc, 'account', ''))}")

        dumped = {"done": not a.dump_raw}

        def query(start: str, stop: str) -> QueryResult:
            try:
                res = sdk.stock.filled_history(acc, start, stop)
            except Exception as exc:  # noqa: BLE001
                return False, None, f"例外：{exc}"
            items = list(getattr(res, "data", None) or [])
            if items and not dumped["done"]:
                print(f"[原始欄位] {_public_fields(items[0])}")
                dumped["done"] = True
            return bool(getattr(res, "is_success", False)), items, str(getattr(res, "message", "") or "")

        rows, notes = collect_fills(query, windows, stop_after_empty=stop_after)
        for n in notes:
            print("  " + n)

        out = Path(a.out)
        merged = merge_rows(read_rows(out), rows)
        write_rows(out, merged)
        day_trade = sum(1 for r in merged if r.get("order_type") == "DayTrade")
        dates = sorted({r["date"] for r in merged if r.get("date")})
        span = f"{dates[0]} ~ {dates[-1]}" if dates else "無"
        print(f"\n[完成] 本次抓到 {len(rows)} 筆；檔案累計 {len(merged)} 筆（當沖 {day_trade} 筆，"
              f"{len({r['stock_no'] for r in merged})} 檔，期間 {span}）→ {out}")

        if a.with_realized:
            res = sdk.accounting.realized_gains_and_loses(acc)
            if getattr(res, "is_success", False):
                rrows = [realized_to_row(x) for x in (getattr(res, "data", None) or [])]
                rpath = out.parent / f"realized_fubon_{now:%Y%m%d}.csv"
                write_rows(rpath, rrows, REALIZED_COLUMNS)
                rdates = sorted({r["date"] for r in rrows if r.get("date")})
                print(f"[已實現損益] {len(rrows)} 筆，期間 {rdates[0] + ' ~ ' + rdates[-1] if rdates else '無'} → {rpath}")
            else:
                print(f"[已實現損益] 查詢失敗：{getattr(res, 'message', '')}")
    finally:
        _close(sdk)
    return 0


if __name__ == "__main__":
    sys.exit(main())

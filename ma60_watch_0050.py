#!/usr/bin/env python3
"""
0050 > MA60 盤後 Telegram 狀態提醒 (ma60_watch_0050.py)
==========================================================================
用途：
  - 免登入富邦 API，直接抓臺灣證券交易所（TWSE）公開 STOCK_DAY 日線資料
  - 結合 data/ex_rights_twse.json（若有）處理除權息還原與分割保護，
    並將 MA60 / MA20 換算回「最新交易日實際價位基準」，方便直接對照盤價
  - 每天盤後（預設排程週一～五 16:00）推播 Telegram 狀態提醒：
      * 今日收盤價、漲跌、MA60、乖離率、連續站上／跌破天數
      * 若發生狀態切換（站上 ↔ 跌破 MA60），於標題醒目標註
      * 遇台股休市（最新資料日 < 今日）或已推播過同一日，排程模式下自動安靜略過
  - 純行情通知，不含任何下單功能；Telegram Token 僅由 .env 讀取。

使用範例：
  .venv\\Scripts\\python.exe ma60_watch_0050.py --dry-run
  .venv\\Scripts\\python.exe ma60_watch_0050.py --force
  .venv\\Scripts\\python.exe ma60_watch_0050.py --scheduled
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests
from dotenv import load_dotenv

from overnight_study import load_ex_cache
from telegram_notify import is_telegram_notify_enabled, send_telegram_message

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
STOCK_DAY_URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"
SYMBOL = "0050"
EX_CACHE = BASE_DIR / "data" / "ex_rights_twse.json"
STATE_FILE = BASE_DIR / "data" / "0050_ma60_state.json"
LOG_FILE = BASE_DIR / "logs" / "0050_ma60.log"


@dataclass
class DailyClose:
    date: str          # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    change: Optional[float]   # 漲跌價差（除息日為 None，因證交所標記 X）
    is_ex_mark: bool = False  # 證交所標記 X（除權息／不可比價差）


@dataclass
class RegimeSnapshot:
    date: str
    raw_close: float
    prev_close: Optional[float]
    day_ret_pct: float
    ma20: float
    ma60: float
    ma60_prev: float
    ma60_5d_ago: Optional[float]
    above_ma60: bool
    prev_above_ma60: bool
    flipped: bool
    streak_days: int
    dist_pct: float           # (raw_close / ma60 - 1) * 100
    n_bars: int


def _parse_float(s: str) -> Optional[float]:
    cleaned = str(s).replace(",", "").replace("+", "").strip()
    if not cleaned or cleaned in ("--", "---"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_roc_slash_date(s: str) -> str:
    """解析 '115/12/22' 格式民國日期為 '2026-12-22'。"""
    parts = str(s).strip().split("/")
    if len(parts) != 3:
        raise ValueError(f"無法解析民國日期：{s}")
    y, m, d = int(parts[0]) + 1911, int(parts[1]), int(parts[2])
    return f"{y:04d}-{m:02d}-{d:02d}"


def parse_stock_day_rows(rows: Iterable[Sequence[str]]) -> List[DailyClose]:
    """解析 TWSE STOCK_DAY 的 data 陣列：日期,股數,金額,開盤,最高,最低,收盤,漲跌價差,筆數。"""
    out: List[DailyClose] = []
    for row in rows:
        if len(row) < 8:
            continue
        try:
            d = parse_roc_slash_date(row[0])
        except ValueError:
            continue
        c = _parse_float(row[6])
        o = _parse_float(row[3])
        h = _parse_float(row[4])
        lo = _parse_float(row[5])
        if c is None or c <= 0:
            continue
        raw_chg = str(row[7]).strip()
        is_ex = raw_chg.upper().startswith("X")
        chg = None if is_ex else _parse_float(raw_chg)
        out.append(DailyClose(
            date=d,
            open=o if o and o > 0 else c,
            high=h if h and h > 0 else c,
            low=lo if lo and lo > 0 else c,
            close=c,
            change=chg,
            is_ex_mark=is_ex,
        ))
    return out


def _month_starts_back(end_day: date, months: int) -> List[date]:
    """由 end_day 往前列出 months 個月的月初日期（由舊到新）。"""
    out: List[date] = []
    y, m = end_day.year, end_day.month
    for _ in range(months):
        out.append(date(y, m, 1))
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    out.reverse()
    return out


def fetch_0050_daily(
    *,
    months: int = 5,
    today: Optional[date] = None,
    sleep_sec: float = 1.2,
    timeout: int = 15,
    get_fn=None,
) -> List[DailyClose]:
    """向證交所公開 STOCK_DAY 抓取近 N 個月的 0050 日線資料（由舊到新去重）。"""
    end_day = today or date.today()
    http_get = get_fn or requests.get
    by_date: Dict[str, DailyClose] = {}
    starts = _month_starts_back(end_day, months)
    for idx, dt in enumerate(starts):
        resp = http_get(
            STOCK_DAY_URL,
            params={"response": "json", "date": dt.strftime("%Y%m%d"), "stockNo": SYMBOL},
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        payload = resp.json()
        stat = str(payload.get("stat") or "")
        # 當月尚未開市（例如月初假日）可能回傳無資料訊息，容許略過
        if stat == "OK":
            for bar in parse_stock_day_rows(payload.get("data") or []):
                by_date[bar.date] = bar
        elif "沒有符合條件" not in stat and "無資料" not in stat:
            raise RuntimeError(f"TWSE STOCK_DAY {dt:%Y-%m} 查詢失敗：{stat}")
        if idx < len(starts) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)
    return [by_date[d] for d in sorted(by_date)]


def build_adjusted_closes(
    bars: Sequence[DailyClose],
    ex_map: Optional[Dict[Tuple[str, str], float]] = None,
    *,
    symbol: str = SYMBOL,
    max_gap: float = 0.105,
) -> List[float]:
    """
    將日線收盤價還原並縮放到「最新交易日實際價位基準」：
      - 除權息日優先使用 TWSE TWT49U 除權息參考價
      - 若當日跳空超過 ±10.5%（如 0050 拆股），視為分割事件保護，該日報酬率歸零
      - 最終等比縮放使最後一日的還原價 == 最後一日原始收盤價
    """
    if not bars:
        return []
    ex = ex_map or {}
    adj: List[float] = [100.0]
    for i in range(1, len(bars)):
        prev_b, b = bars[i - 1], bars[i]
        ex_ref = ex.get((symbol, b.date))
        if ex_ref and ex_ref > 0:
            r = b.close / ex_ref - 1.0
        elif b.is_ex_mark:
            # 標記 X 但本地快取沒有參考價時，改用盤中漲跌近似，避免假跳空
            r = (b.close / b.open - 1.0) if b.open > 0 else 0.0
        else:
            r = (b.close / prev_b.close - 1.0) if prev_b.close > 0 else 0.0
        if abs(r) > max_gap:
            r = 0.0
        adj.append(adj[-1] * (1.0 + r))
    scale = bars[-1].close / adj[-1] if adj[-1] > 0 else 1.0
    return [x * scale for x in adj]


def evaluate_regime(
    bars: Sequence[DailyClose],
    ex_map: Optional[Dict[Tuple[str, str], float]] = None,
) -> RegimeSnapshot:
    """計算最新一日的 0050 > MA60 狀態、連續天數與是否發生切換。"""
    if len(bars) < 62:
        raise ValueError(f"資料筆數不足（{len(bars)} 根，至少需要 62 根才能判斷 MA60 與切換）。")
    adj = build_adjusted_closes(bars, ex_map)
    n = len(bars)
    ma60_series: List[Optional[float]] = [
        statistics.fmean(adj[i - 59: i + 1]) if i >= 59 else None
        for i in range(n)
    ]
    ma20 = statistics.fmean(adj[-20:])
    ma60 = ma60_series[-1]
    ma60_prev = ma60_series[-2]
    assert ma60 is not None and ma60_prev is not None
    ma60_5d = ma60_series[-6] if n >= 65 else None

    above = adj[-1] > ma60
    prev_above = adj[-2] > ma60_prev
    flipped = above != prev_above

    # 連續處於目前狀態（above/below MA60）的交易日數
    streak = 0
    for i in range(n - 1, 58, -1):
        m = ma60_series[i]
        if m is None:
            break
        if (adj[i] > m) == above:
            streak += 1
        else:
            break

    last = bars[-1]
    prev_b = bars[-2]
    ex_ref = (ex_map or {}).get((SYMBOL, last.date))
    if ex_ref and ex_ref > 0:
        day_ret_pct = (last.close / ex_ref - 1.0) * 100.0
    elif last.change is not None and (last.close - last.change) > 0:
        day_ret_pct = (last.change / (last.close - last.change)) * 100.0
    elif prev_b.close > 0:
        day_ret_pct = (last.close / prev_b.close - 1.0) * 100.0
    else:
        day_ret_pct = 0.0

    dist_pct = (last.close / ma60 - 1.0) * 100.0
    return RegimeSnapshot(
        date=last.date,
        raw_close=last.close,
        prev_close=prev_b.close,
        day_ret_pct=day_ret_pct,
        ma20=ma20,
        ma60=ma60,
        ma60_prev=ma60_prev,
        ma60_5d_ago=ma60_5d,
        above_ma60=above,
        prev_above_ma60=prev_above,
        flipped=flipped,
        streak_days=streak,
        dist_pct=dist_pct,
        n_bars=n,
    )


def format_message(snap: RegimeSnapshot) -> str:
    """組裝適合手機閱讀的純文字 Telegram 提醒訊息。"""
    if snap.flipped and snap.above_ma60:
        header = "🚀【0050 盤後｜狀態切換：站上 MA60】"
        action = "由弱轉強，符合 0050 > MA60 進場／回補條件"
    elif snap.flipped and not snap.above_ma60:
        header = "⚠️【0050 盤後｜狀態切換：跌破 MA60】"
        action = "由強轉弱，符合 0050 ≤ MA60 減碼／避險條件"
    elif snap.above_ma60:
        header = "🟢【0050 盤後｜多頭續抱（> MA60）】"
        action = f"維持多頭狀態（已連續 {snap.streak_days} 個交易日站上 MA60）"
    else:
        header = "🔴【0050 盤後｜空手避險（≤ MA60）】"
        action = f"維持轉弱狀態（已連續 {snap.streak_days} 個交易日低於 MA60）"

    slope_str = "資料不足"
    if snap.ma60_5d_ago is not None and snap.ma60_5d_ago > 0:
        diff_pct = (snap.ma60 / snap.ma60_5d_ago - 1.0) * 100.0
        arrow = "↗ 向上" if diff_pct > 0.1 else ("↘ 向下" if diff_pct < -0.1 else "→ 走平")
        slope_str = f"{arrow}（5日 {diff_pct:+.2f}%）"

    return "\n".join([
        header,
        f"日期：{snap.date}",
        f"收盤：{snap.raw_close:.2f}（{snap.day_ret_pct:+.2f}%）",
        f"MA60：{snap.ma60:.2f}（乖離 {snap.dist_pct:+.2f}%）",
        f"MA20：{snap.ma20:.2f}｜MA60 斜率：{slope_str}",
        f"判讀：{action}",
        "備註：資料來源 TWSE 盤後官方日線（已除權息／分割還原）；僅供紀律參考，無自動下單。",
    ])


def load_state(path: Path = STATE_FILE) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(path: Path, snap: RegimeSnapshot) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "last_date": snap.date,
                "last_regime": "BULL" if snap.above_ma60 else "BEAR",
                "raw_close": round(snap.raw_close, 4),
                "ma60": round(snap.ma60, 4),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("ma60_watch_0050")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:
        pass
    return logger


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv(BASE_DIR / ".env")
    ap = argparse.ArgumentParser(description="0050 > MA60 盤後 Telegram 狀態提醒（唯讀 TWSE 公開資料）")
    ap.add_argument("--dry-run", action="store_true", help="只印出訊息，不發送 Telegram 也不更新狀態檔")
    ap.add_argument("--force", action="store_true", help="忽略休市與重複日期檢查，強制發送最新交易日狀態")
    ap.add_argument("--scheduled", action="store_true", help="排程模式：非交易日或已推播過則安靜略過")
    ap.add_argument("--months", type=int, default=5, help="回抓月數（預設 5 個月約 100 交易日）")
    args = ap.parse_args(argv)

    log = _setup_logger()
    today_str = date.today().isoformat()

    try:
        ex_map = load_ex_cache(EX_CACHE) or {}
        bars = fetch_0050_daily(months=args.months)
        snap = evaluate_regime(bars, ex_map)
    except Exception as exc:
        log.error("抓取或計算 0050 > MA60 失敗：%s", exc)
        return 1

    state = load_state()
    if not args.force and not args.dry_run:
        if args.scheduled and snap.date < today_str:
            log.info("今日 %s 無新收盤資料（最新為 %s，可能休市或尚未公布），安靜略過。", today_str, snap.date)
            return 0
        if state.get("last_date") == snap.date:
            log.info("交易日 %s 已推播過，略過重複發送（如需重發請加 --force）。", snap.date)
            return 0

    msg = format_message(snap)
    print("\n" + msg + "\n")

    if args.dry_run:
        log.info("[DRY-RUN] 未發送 Telegram，未更新狀態檔。")
        return 0

    if not is_telegram_notify_enabled():
        log.warning("Telegram 推播未啟用或 .env 缺少設定（ENABLE_TELEGRAM_NOTIFY / TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID）。")
        return 1

    ok = send_telegram_message(msg, logger=log)
    if ok:
        save_state(STATE_FILE, snap)
        log.info("已推播 0050 > MA60 盤後狀態（%s，%s）。", snap.date, "BULL" if snap.above_ma60 else "BEAR")
        return 0

    log.error("Telegram 推播失敗，未更新狀態檔。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

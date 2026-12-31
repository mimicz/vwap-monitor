#!/usr/bin/env python3
"""
富邦新一代 API (fubon_neo) 盤中 5 分 K + VWAP 起漲／起跌訊號監控與 LINE 推播工具
==========================================================================
用途：
  - 盤中每 5 分鐘（K 棒收定後 5 秒）自動抓取指定標的之即時報價與 5 分 K 線
  - 計算真實成交量加權均價（VWAP），並套用「起漲點／起跌點」與「跳空開高出貨過濾」規則
  - 觸發訊號時透過 LINE Messaging API 推播至個人 LINE，並寫入 logs/signals_YYYYMMDD.csv
  - 內建交易日／休市日檢查、API 429 限速指數退避重試、斷線自動重連與開收盤狀態推播

安全邊界：
  - 本工具僅做行情查詢與訊號推播，嚴禁串接或執行任何自動下單功能。
  - 所有帳號、密碼、憑證與 LINE Token 僅存於本機 .env，絕不寫入程式碼或日誌。

執行方式：
  python fubon_vwap_monitor.py                     # 盤中持續每 5 分鐘監控（09:20–13:25）
  python fubon_vwap_monitor.py --once              # 立即單次檢查一次
  python fubon_vwap_monitor.py --once --dump-raw   # 單次檢查並印出富邦 API 原始欄位結構
  python fubon_vwap_monitor.py --once --dry-run    # 單次檢查但不實際發送 LINE 推播
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar
from zoneinfo import ZoneInfo

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from rvol_cache import (
    build_or_update_rvol_cache,
    build_or_update_volatility_cache,
    calc_rvol,
    format_rvol_tag,
    load_rvol_cache,
    load_volatility_cache,
)
from strategy_core import (
    Candle,
    StrategyParams,
    compute_vwap_and_bands,
    evaluate_bar_signals,
    evaluate_long_exit,
    evaluate_short_exit,
    extract_hhmm,
    round_down_tw_tick,
    round_up_tw_tick,
)
from closing_auction_advisor import (
    AuctionAdvice,
    DEFAULT_MODEL_PATH,
    format_auction_advisory,
    load_auction_model,
    score_symbol_auction,
)
from fetch_fills_fubon import fill_to_row, pick_stock_account
from telegram_notify import is_telegram_notify_enabled, send_telegram_message
import monitor_exit_bridge as exit_bridge
from windows_notify import send_windows_notification

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
LINE_PUSH_ENDPOINT = "https://api.line.me/v2/bot/message/push"
LOGS_DIR = Path(__file__).resolve().parent / "logs"
DEFAULT_POSITIONS_PATH = Path(__file__).resolve().parent / "positions.txt"
AUTO_SYNC_BEGIN = "# === AUTO-SYNC BEGIN (當日成交自動同步，請勿手動修改此區塊內) ==="
AUTO_SYNC_END = "# === AUTO-SYNC END ==="

T = TypeVar("T")

# 台灣證券交易所已知國定休市日（2026–2027 主要休市日；颱風假／補假可於 .env 的 EXTRA_HOLIDAYS 補充）
DEFAULT_TW_HOLIDAYS: Dict[str, str] = {
    # 2026
    "2026-01-01": "中華民國開國紀念日",
    "2026-02-12": "農曆春節假期（市場無交易）",
    "2026-02-13": "農曆春節假期（市場無交易）",
    "2026-02-16": "農曆除夕",
    "2026-02-17": "農曆春節初一",
    "2026-02-18": "農曆春節初二",
    "2026-02-19": "農曆春節初三",
    "2026-02-20": "農曆春節補假",
    "2026-02-27": "和平紀念日補假",
    "2026-04-03": "兒童節補假",
    "2026-04-06": "民族掃墓節補假",
    "2026-05-01": "勞動節",
    "2026-06-19": "端午節",
    "2026-09-25": "中秋節",
    "2026-10-09": "國慶日補假",
    # 2027
    "2027-01-01": "中華民國開國紀念日",
    "2027-02-05": "農曆除夕",
    "2027-02-08": "農曆春節假期",
    "2027-02-09": "農曆春節假期",
    "2027-02-10": "農曆春節假期",
    "2027-03-01": "和平紀念日補假",
    "2027-04-05": "兒童節／民族掃墓節",
    "2027-05-01": "勞動節",
    "2027-06-09": "端午節",
    "2027-09-15": "中秋節",
    "2027-10-11": "國慶日補假",
}

CSV_HEADERS = [
    "logged_at",
    "bar_time",
    "bar_timestamp",
    "symbol",
    "name",
    "direction",
    "signal_type",
    "close",
    "chg_pct",
    "vwap",
    "vol_ratio",
    "gap_pct",
    "gap_filter_active",
    "line_sent",
]


@dataclass
class SignalEvent:
    bar_time: str
    bar_timestamp: str
    symbol: str
    name: str
    direction: str          # LONG / SHORT / SHORT_COVER / WARN
    signal_type: str        # 訊號中文名稱
    close: float
    chg_pct: float
    vwap: float
    vol_ratio: float
    gap_pct: float
    gap_filter_active: bool
    message: str


@dataclass
class ActiveShortPosition:
    entry_time: str
    entry_timestamp: str
    entry_price: float
    entry_vwap: float


@dataclass
class ManualPosition:
    symbol: str
    side: str               # "LONG" | "SHORT"
    entry_price: float
    shares: int = 1000      # 單位：股（含零股）
    entry_time: Optional[str] = None      # 選填：進場時間 HH:MM（給移動停損算進場後最高／最低價）
    init_stop: Optional[float] = None     # 選填：初始停損價

    def key(self) -> Tuple[str, str, float]:
        return (self.symbol, self.side, round(self.entry_price, 4))


_SIDE_ALIAS = {
    "LONG": "LONG",
    "BUY": "LONG",
    "L": "LONG",
    "多": "LONG",
    "買": "LONG",
    "買進": "LONG",
    "SHORT": "SHORT",
    "SELL": "SHORT",
    "S": "SHORT",
    "空": "SHORT",
    "賣": "SHORT",
    "賣出": "SHORT",
    "放空": "SHORT",
}


def _parse_position_line(raw: str) -> Optional[ManualPosition]:
    """解析單行 positions.txt（單位：股）；空白、註解或格式不完整時回傳 None。"""
    line = raw.split("#", 1)[0].strip()
    if not line:
        return None
    parts = [p.strip() for p in line.replace("，", ",").replace("\t", ",").split(",") if p.strip()]
    if len(parts) < 3:
        return None
    sym = parts[0].upper()
    side = _SIDE_ALIAS.get(parts[1].upper()) or _SIDE_ALIAS.get(parts[1])
    if not side:
        return None
    try:
        entry_price = float(parts[2])
    except ValueError:
        return None
    if entry_price <= 0:
        return None
    shares = 1000
    if len(parts) >= 4:
        try:
            shares = max(1, int(float(parts[3])))
        except ValueError:
            shares = 1000
    entry_time: Optional[str] = None
    if len(parts) >= 5 and len(parts[4]) >= 4 and ":" in parts[4]:
        entry_time = parts[4].zfill(5)[:5]
    init_stop: Optional[float] = None
    if len(parts) >= 6:
        try:
            init_stop = float(parts[5]) if float(parts[5]) > 0 else None
        except ValueError:
            init_stop = None
    return ManualPosition(
        symbol=sym,
        side=side,
        entry_price=entry_price,
        shares=shares,
        entry_time=entry_time,
        init_stop=init_stop,
    )


def load_positions_file(path: Path = DEFAULT_POSITIONS_PATH) -> List[ManualPosition]:
    """
    讀取真實成交部位追蹤檔（positions.txt）。
    格式：代號,方向(LONG/SHORT/多/空),成交均價[,股數[,進場時間HH:MM[,初始停損價]]]
    （後兩欄只有啟用 --exit-profile 時才會用到）
    忽略空白行、# 註解行與格式不完整行（絕不中斷盤中監控）。
    """
    if not path.exists():
        return []

    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return []

    positions: List[ManualPosition] = []
    for raw in lines:
        pos = _parse_position_line(raw)
        if pos is not None:
            positions.append(pos)
    return positions


def compute_open_positions_from_today_fills(
    fills: Sequence[Dict[str, Any]],
    *,
    today_str: str,
) -> Tuple[List[ManualPosition], Set[Tuple[str, str]], List[Tuple[str, int]]]:
    """
    由「當日」成交明細（單位：股）以 FIFO 配對計算尚未平倉部位：
      - 僅採計 date == today_str 的紀錄（當天沒有交易的不寫入）
      - 未平倉買進 -> LONG；未平倉現沖（DayTrade）賣出 -> SHORT
      - 未平倉現股（Stock）單獨賣出疑似賣出既有庫存，略過並回報於 skipped_stock_sells
    回傳：(open_positions, closed_sides_today, skipped_stock_sells)
    """
    today_rows = [r for r in fills if str(r.get("date", "")).strip() == today_str]
    today_rows.sort(
        key=lambda r: (
            str(r.get("filled_time", "")),
            str(r.get("filled_no", "")),
            str(r.get("order_no", "")),
        )
    )

    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for r in today_rows:
        sym = str(r.get("stock_no", "")).strip().upper()
        if not sym:
            continue
        by_sym.setdefault(sym, []).append(r)

    open_positions: List[ManualPosition] = []
    closed_sides: Set[Tuple[str, str]] = set()
    skipped_stock_sells: List[Tuple[str, int]] = []

    for sym in sorted(by_sym):
        open_longs: List[Dict[str, Any]] = []
        open_shorts: List[Dict[str, Any]] = []
        saw_buy = False
        saw_sell = False
        saw_dt_sell = False

        for r in by_sym[sym]:
            side = str(r.get("buy_sell", "")).strip().upper()
            order_type = str(r.get("order_type", "")).strip()
            try:
                qty = int(float(r.get("filled_qty") or 0))
                price = float(r.get("filled_price") or 0)
            except (TypeError, ValueError):
                continue
            if qty <= 0 or price <= 0:
                continue
            raw_time = str(r.get("filled_time", "")).strip()
            hhmm = raw_time[:5] if len(raw_time) >= 5 and ":" in raw_time else None

            if side == "BUY":
                saw_buy = True
                rem = qty
                while rem > 0 and open_shorts:
                    head = open_shorts[0]
                    matched = min(rem, head["qty"])
                    head["qty"] -= matched
                    rem -= matched
                    if head["qty"] <= 0:
                        open_shorts.pop(0)
                if rem > 0:
                    open_longs.append({"qty": rem, "price": price, "time": hhmm, "order_type": order_type})
            elif side == "SELL":
                saw_sell = True
                if order_type == "DayTrade":
                    saw_dt_sell = True
                rem = qty
                while rem > 0 and open_longs:
                    head = open_longs[0]
                    matched = min(rem, head["qty"])
                    head["qty"] -= matched
                    rem -= matched
                    if head["qty"] <= 0:
                        open_longs.pop(0)
                if rem > 0:
                    open_shorts.append({"qty": rem, "price": price, "time": hhmm, "order_type": order_type})

        if open_longs:
            total_qty = sum(x["qty"] for x in open_longs)
            avg_price = round(sum(x["qty"] * x["price"] for x in open_longs) / float(total_qty), 4)
            entry_time = next((x["time"] for x in open_longs if x.get("time")), None)
            open_positions.append(
                ManualPosition(symbol=sym, side="LONG", entry_price=avg_price, shares=total_qty, entry_time=entry_time)
            )
        elif saw_buy and saw_sell:
            closed_sides.add((sym, "LONG"))

        dt_shorts = [x for x in open_shorts if x.get("order_type") == "DayTrade"]
        non_dt_short_qty = sum(x["qty"] for x in open_shorts if x.get("order_type") != "DayTrade")
        if non_dt_short_qty > 0:
            skipped_stock_sells.append((sym, non_dt_short_qty))
        if dt_shorts:
            total_qty = sum(x["qty"] for x in dt_shorts)
            avg_price = round(sum(x["qty"] * x["price"] for x in dt_shorts) / float(total_qty), 4)
            entry_time = next((x["time"] for x in dt_shorts if x.get("time")), None)
            open_positions.append(
                ManualPosition(symbol=sym, side="SHORT", entry_price=avg_price, shares=total_qty, entry_time=entry_time)
            )
        elif saw_dt_sell and saw_buy and not open_shorts:
            closed_sides.add((sym, "SHORT"))

    return open_positions, closed_sides, skipped_stock_sells


def sync_positions_file_from_fills(
    positions_path: Path,
    open_positions: Sequence[ManualPosition],
    closed_sides: Set[Tuple[str, str]],
    *,
    today_str: str,
    now_hhmm: str,
    dry_run: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Tuple[bool, List[str]]:
    """
    將當日未平倉部位同步至 positions.txt 的 AUTO-SYNC 區塊（單位：股）：
      - 保留區塊外的註解與手動部位（當天沒有交易的絕不更動）
      - 若區塊外已有同 (symbol, side) 手動紀錄則不重複寫入；若當日成交確認已全數平倉則自動加 # 註解
      - 只有內容實際變動才寫檔（原子替換）
    回傳：(是否有變更, 變更摘要訊息列表)
    """
    orig_text = ""
    if positions_path.exists():
        try:
            orig_text = positions_path.read_text(encoding="utf-8-sig")
        except OSError:
            return False, []
    orig_lines = orig_text.splitlines()

    outside_lines: List[str] = []
    had_auto_block = False
    in_block = False
    for line in orig_lines:
        stripped = line.strip()
        if stripped == AUTO_SYNC_BEGIN:
            in_block = True
            had_auto_block = True
            continue
        if stripped == AUTO_SYNC_END:
            in_block = False
            continue
        if not in_block:
            outside_lines.append(line)

    # 檢查區塊外的手動行：記下仍存在的 (symbol, side)，並對確認已平倉者加 # 註解
    manual_active: Dict[Tuple[str, str], ManualPosition] = {}
    notes: List[str] = []
    new_outside: List[str] = []
    for line in outside_lines:
        mp = _parse_position_line(line)
        if mp is None:
            new_outside.append(line)
            continue
        pair = (mp.symbol, mp.side)
        if pair in closed_sides:
            new_outside.append(f"# [自動平倉 {today_str} {now_hhmm}] {line}")
            notes.append(f"手動部位 {mp.symbol}({'多' if mp.side == 'LONG' else '空'}) 當日已平倉，自動加 # 註解")
            continue
        manual_active[pair] = mp
        new_outside.append(line)

    # 組裝 AUTO-SYNC 區塊（跳過區塊外已有的同標的同方向，避免重複推播）
    auto_entries: List[str] = []
    for p in open_positions:
        pair = (p.symbol, p.side)
        if pair in manual_active:
            mp = manual_active[pair]
            if logger is not None and (mp.shares != p.shares or abs(mp.entry_price - p.entry_price) > 0.005):
                logger.warning(
                    "[部位同步] %s（%s）區塊外手動紀錄為 @%.2f×%d股，當日未平倉成交為 @%.2f×%d股（不重複寫入，請確認手動行是否需調整）",
                    p.symbol,
                    "多" if p.side == "LONG" else "空",
                    mp.entry_price,
                    mp.shares,
                    p.entry_price,
                    p.shares,
                )
            continue
        side_txt = "long" if p.side == "LONG" else "short"
        price_txt = f"{p.entry_price:.4f}".rstrip("0").rstrip(".")
        if p.entry_time:
            auto_entries.append(f"{p.symbol},{side_txt},{price_txt},{p.shares},{p.entry_time}")
        else:
            auto_entries.append(f"{p.symbol},{side_txt},{price_txt},{p.shares}")

    new_lines = list(new_outside)
    if auto_entries or had_auto_block:
        while new_lines and not new_lines[-1].strip():
            new_lines.pop()
        if new_lines:
            new_lines.append("")
        new_lines.append(AUTO_SYNC_BEGIN)
        new_lines.extend(auto_entries)
        new_lines.append(AUTO_SYNC_END)

    new_text = "\n".join(new_lines) + ("\n" if new_lines else "")
    old_norm = "\n".join(orig_lines) + ("\n" if orig_lines else "")
    if new_text == old_norm:
        return False, notes

    if auto_entries:
        notes.append(f"自動同步 {len(auto_entries)} 筆當日未平倉：{', '.join(auto_entries)}")
    elif had_auto_block:
        notes.append("清空當日自動同步區塊（目前無當日未平倉部位）")

    if dry_run:
        if logger is not None:
            logger.info("[部位同步][dry-run] 預計更新 %s：%s", positions_path.name, "；".join(notes))
        return True, notes

    tmp_path = positions_path.with_name(f".{positions_path.name}.tmp")
    tmp_path.write_text(new_text, encoding="utf-8")
    tmp_path.replace(positions_path)
    if logger is not None:
        logger.info("[部位同步] 已更新 %s：%s", positions_path.name, "；".join(notes))
    return True, notes


def sync_positions_if_updated(
    current_positions: List[ManualPosition],
    positions_path: Path,
    *,
    last_mtime_ns: Optional[int],
    logger: logging.Logger,
) -> Tuple[List[ManualPosition], bool, Optional[int]]:
    """
    盤中熱重載 positions.txt：
    若檔案修改時間變動，重新載入使用者真實成交部位，回傳 (最新部位清單, 是否有變更, 最新 mtime_ns)。
    """
    if not positions_path.exists():
        if current_positions:
            logger.info("[部位追蹤] %s 已移除，清空手動部位追蹤。", positions_path.name)
            return [], True, None
        return [], False, None

    try:
        mtime_ns = positions_path.stat().st_mtime_ns
    except OSError:
        return current_positions, False, last_mtime_ns

    if last_mtime_ns is not None and mtime_ns == last_mtime_ns:
        return current_positions, False, last_mtime_ns

    loaded = load_positions_file(positions_path)
    changed = loaded != current_positions
    if changed:
        summary = ", ".join(
            f"{p.symbol}({'多' if p.side == 'LONG' else '空'}@{p.entry_price:.2f}x{p.shares:,}股)"
            for p in loaded
        ) or "（無追蹤中部位）"
        logger.info("[部位追蹤] 偵測到 %s 變更 -> %s", positions_path.name, summary)
    return loaded, changed, mtime_ns


def setup_logger(now_dt: Optional[datetime] = None) -> logging.Logger:
    """初始化同時輸出到終端機與 logs/monitor_YYYYMMDD.log 的日誌器。"""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    dt = now_dt or datetime.now(TZ_TAIPEI)
    log_path = LOGS_DIR / f"monitor_{dt.strftime('%Y%m%d')}.log"

    logger = logging.getLogger("fubon_vwap_monitor")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    return logger


def get_env_required(key: str) -> str:
    val = os.getenv(key, "").strip()
    if not val:
        raise RuntimeError(f"缺少必要環境變數：{key}（請檢查 .env 或系統環境變數）")
    return val


def parse_date_set(env_value: str) -> Set[str]:
    """解析以逗號分隔的 YYYY-MM-DD 日期清單。"""
    result: Set[str] = set()
    for part in env_value.split(","):
        cleaned = part.strip()
        if cleaned:
            result.add(cleaned)
    return result


def is_trading_day(
    target_date: date,
    extra_holidays: Optional[Set[str]] = None,
    force_trading_days: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """檢查指定日期是否為台股交易日，回傳 (是否開市, 說明原因)。"""
    date_str = target_date.strftime("%Y-%m-%d")

    if force_trading_days and date_str in force_trading_days:
        return True, "強制指定為交易日"

    if target_date.weekday() >= 5:
        weekday_zh = "週六" if target_date.weekday() == 5 else "週日"
        return False, f"{weekday_zh}休市"

    if extra_holidays and date_str in extra_holidays:
        return False, "自訂休市日（EXTRA_HOLIDAYS）"

    if date_str in DEFAULT_TW_HOLIDAYS:
        return False, f"國定休市日（{DEFAULT_TW_HOLIDAYS[date_str]}）"

    return True, "正常交易日"


def as_dict(obj: Any) -> dict:
    """相容 dict 與 SDK 物件回傳格式，統一轉為 dict。"""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return {}


def is_line_notify_enabled() -> bool:
    """檢查環境變數 ENABLE_LINE_NOTIFY（預設啟用 True）。"""
    flag = os.getenv("ENABLE_LINE_NOTIFY", "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def send_line_message(
    text: str,
    token: str,
    user_id: str,
    dry_run: bool = False,
    max_retries: int = 2,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """透過 LINE Messaging API 發送 Push 推播訊息（含暫時性錯誤重試）。"""
    log = logger or logging.getLogger("fubon_vwap_monitor")

    if dry_run:
        log.info("[DRY-RUN] 略過實際 LINE 推播，訊息內容：\n%s", text)
        return False

    if not token or not user_id:
        return False

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "to": user_id,
        "messages": [{"type": "text", "text": text[:4900]}],
    }

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                LINE_PUSH_ENDPOINT, headers=headers, json=payload, timeout=10
            )
            if resp.status_code == 200:
                return True

            retryable = resp.status_code == 429 or resp.status_code >= 500
            log.warning(
                "[LINE 推播失敗] HTTP %s: %s（第 %d/%d 次）",
                resp.status_code,
                resp.text[:300],
                attempt + 1,
                max_retries + 1,
            )
            if not retryable or attempt >= max_retries:
                return False
        except requests.RequestException as exc:
            log.warning(
                "[LINE 連線錯誤] %s（第 %d/%d 次）",
                exc,
                attempt + 1,
                max_retries + 1,
            )
            if attempt >= max_retries:
                return False

        time.sleep(1.5 * (2 ** attempt))

    return False


def append_signals_to_csv(
    events: List[SignalEvent],
    line_sent: bool,
    now_dt: Optional[datetime] = None,
    logs_dir: Path = LOGS_DIR,
) -> Path:
    """將觸發的訊號逐筆追加寫入 logs/signals_YYYYMMDD.csv（UTF-8 with BOM 便於 Excel 開啟）。"""
    logs_dir.mkdir(parents=True, exist_ok=True)
    dt = now_dt or datetime.now(TZ_TAIPEI)
    csv_path = logs_dir / f"signals_{dt.strftime('%Y%m%d')}.csv"
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    with csv_path.open("a", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        if not file_exists:
            writer.writerow(CSV_HEADERS)

        logged_at = dt.strftime("%Y-%m-%d %H:%M:%S")
        for ev in events:
            writer.writerow(
                [
                    logged_at,
                    ev.bar_time,
                    ev.bar_timestamp,
                    ev.symbol,
                    ev.name,
                    ev.direction,
                    ev.signal_type,
                    f"{ev.close:.2f}",
                    f"{ev.chg_pct:+.2f}",
                    f"{ev.vwap:.3f}",
                    f"{ev.vol_ratio:.2f}",
                    f"{ev.gap_pct:+.2f}",
                    str(ev.gap_filter_active),
                    str(line_sent),
                ]
            )
    return csv_path


def parse_candles_with_vwap(raw_data: List[Any]) -> List[Candle]:
    """
    將富邦 5 分 K 資料轉換為 Candle 物件，並透過 strategy_core.compute_vwap_and_bands
    同步計算官方累計 VWAP 與 ±1σ / +2σ 標準差通道。
    """
    candles: List[Candle] = []
    for raw_item in raw_data:
        item = as_dict(raw_item)
        o = float(item.get("open") or 0)
        h = float(item.get("high") or 0)
        l = float(item.get("low") or 0)
        c = float(item.get("close") or 0)
        v = float(item.get("volume") or 0)
        official_avg = float(item.get("average") or 0)
        ts = str(item.get("date") or item.get("timestamp") or "")
        if c <= 0:
            continue
        candles.append(
            Candle(
                timestamp=ts,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=v,
                average=official_avg,
            )
        )
    return compute_vwap_and_bands(candles)


def select_completed_candles(candles: List[Candle], now_dt: datetime) -> List[Candle]:
    """
    若最後一根 K 棒屬於目前尚未收定的 5 分鐘區間，剔除該未完成 K 棒，
    回傳截至最新「剛收定」之 5 分 K 序列。
    """
    curr_slot_hhmm = f"{now_dt.hour:02d}:{(now_dt.minute // 5) * 5:02d}"
    if len(candles) >= 2 and extract_hhmm(candles[-1].timestamp) == curr_slot_hhmm:
        return candles[:-1]
    return candles


def select_completed_1m_candles(candles: List[Candle], now_dt: datetime) -> List[Candle]:
    """若最後一根 1 分 K 屬於目前尚未收定的分鐘，剔除該未完成 K 棒。"""
    curr_hhmm = now_dt.strftime("%H:%M")
    if len(candles) >= 2 and extract_hhmm(candles[-1].timestamp) == curr_hhmm:
        return candles[:-1]
    return candles


def detect_1m_volume_spike(
    candles: Sequence[Candle],
    *,
    multiplier: float = 5.0,
    min_volume: float = 300.0,
    min_baseline: float = 10.0,
    baseline_mode: str = "prev5",
    day_avg_multiplier: float = 3.0,
) -> Optional[dict]:
    """
    偵測最新一根「已收定 1 分 K」是否出現明顯爆量：
      1. 相對短期：成交量 >= 前 5 分均量（或前 1 分）× multiplier
      2. 相對當日：成交量 >= 當日先前所有已收定 1 分 K 均量 × day_avg_multiplier（避開冷清期分母太小的假爆量）
      3. 絕對量能：成交量 >= min_volume 張（預設 300 張）
    僅為純觀察提醒，不改變既有 5 分 K 停損停利策略。
    """
    lookback = 1 if baseline_mode == "prev1" else 5
    if len(candles) < lookback + 1:
        return None
    curr = candles[-1]
    bar_time = curr.time or extract_hhmm(curr.timestamp)
    if bar_time and (bar_time < "09:05" or bar_time >= "13:25"):
        return None
    if curr.volume < min_volume or curr.close <= 0:
        return None

    prev_bars = candles[-(lookback + 1) : -1]
    baseline_vol = sum(b.volume for b in prev_bars) / float(lookback)
    if baseline_vol < min_baseline:
        return None
    vol_ratio = curr.volume / baseline_vol
    if vol_ratio < multiplier:
        return None

    prior_day_bars = candles[:-1]
    day_avg_vol = sum(b.volume for b in prior_day_bars) / float(len(prior_day_bars))
    if day_avg_multiplier > 0:
        if day_avg_vol <= 0 or (curr.volume / day_avg_vol) < day_avg_multiplier:
            return None
    day_vol_ratio = (curr.volume / day_avg_vol) if day_avg_vol > 0 else 0.0

    day_high = max(b.high for b in candles)
    day_low = min(b.low for b in candles)
    pos_in_day = ((curr.close - day_low) / (day_high - day_low)) if day_high > day_low else 0.5
    span = curr.high - curr.low
    upper_wick = (curr.high - max(curr.open, curr.close)) / span if span > 0 else 0.0
    lower_wick = (min(curr.open, curr.close) - curr.low) / span if span > 0 else 0.0
    if curr.close > curr.open:
        bar_dir = "紅K"
    elif curr.close < curr.open:
        bar_dir = "黑K"
    else:
        bar_dir = "十字"
    bar_ret_pct = ((curr.close / curr.open - 1.0) * 100.0) if curr.open > 0 else 0.0

    return {
        "bar_time": bar_time,
        "bar_timestamp": curr.timestamp,
        "open": curr.open,
        "high": curr.high,
        "low": curr.low,
        "close": curr.close,
        "vwap": curr.vwap,
        "volume": curr.volume,
        "baseline_vol": baseline_vol,
        "vol_ratio": vol_ratio,
        "day_avg_vol": day_avg_vol,
        "day_vol_ratio": day_vol_ratio,
        "bar_dir": bar_dir,
        "bar_ret_pct": bar_ret_pct,
        "pos_in_day": pos_in_day,
        "upper_wick_ratio": upper_wick,
        "lower_wick_ratio": lower_wick,
    }


def format_1m_volume_spike_message(
    symbol: str,
    name: str,
    spike: dict,
    ref_price: float = 0.0,
    baseline_mode: str = "prev5",
) -> str:
    base_lbl = "前1分" if baseline_mode == "prev1" else "前5分均量"
    chg_s = ""
    if ref_price > 0:
        chg_s = f"｜距昨收 {((spike['close'] / ref_price - 1.0) * 100.0):+.2f}%"
    day_avg_s = ""
    if spike.get("day_avg_vol", 0) > 0:
        day_avg_s = f"；當日均量 {spike['day_avg_vol']:,.0f} 張的 {spike['day_vol_ratio']:.1f}x"
    return (
        f"⚠️【1分K爆量觀察｜{spike['bar_time']}】{name}（{symbol}）\n"
        f"當分成交量：{spike['volume']:,.0f} 張（{base_lbl} {spike['baseline_vol']:,.0f} 張的 {spike['vol_ratio']:.1f}x{day_avg_s}）\n"
        f"該根 K 棒：{spike['bar_dir']} {spike['open']:.2f} → {spike['close']:.2f}（{spike['bar_ret_pct']:+.2f}%{chg_s}）\n"
        f"當日位置：{spike['pos_in_day']*100:.0f}%（上影 {spike['upper_wick_ratio']*100:.0f}% / 下影 {spike['lower_wick_ratio']*100:.0f}%）\n"
        f"註：純觀察提醒，既有 5 分 K 停損停利不變；歷史統計爆量後略偏延續而非反轉，請自行判讀。"
    )


def evaluate_signals(
    symbol: str,
    name: str,
    quote: dict,
    candles: List[Candle],
    *,
    a_only: bool = False,
    rvol: Optional[float] = None,
    upper2_already_notified: bool = False,
    lower2_already_notified: bool = False,
    active_short: Optional[ActiveShortPosition] = None,
    short_already_traded_today: bool = False,
    manual_positions: Optional[List[ManualPosition]] = None,
    notified_manual_keys: Optional[Set[Tuple[str, str, float]]] = None,
    logger: Optional[logging.Logger] = None,
) -> Tuple[Optional[str], List[SignalEvent]]:
    """
    依最新一根「已收定」的 5 分 K 與 VWAP ±1σ/±2σ 通道判斷：
      - positions.txt 真實成交多／空部位之停利／停損出場訊號（最高優先）
      - 多空開倉訊號（起漲／做空先賣）
      - 系統追蹤空單之「買進回補（停利／停損）」出場訊號
      - 轉弱／警戒／±2σ 通道警訊
    呼叫共用核心 strategy_core，確保與回測程式 100% 同步。
    """
    if len(candles) < 5:
        return None, []

    ref_price = float(quote.get("referencePrice") or quote.get("previousClose") or 0)
    open_price = float(quote.get("openPrice") or candles[0].open)
    official_vwap = float(quote.get("avgPrice") or candles[-1].vwap)
    early_high = max(b.high for b in candles[:4])

    curr = candles[-1]
    prev = candles[-2]
    bar_time = curr.time or extract_hhmm(curr.timestamp)
    chg_pct = ((curr.close - ref_price) / ref_price * 100.0) if ref_price > 0 else 0.0
    gap_pct = ((open_price - ref_price) / ref_price * 100.0) if ref_price > 0 else 0.0
    rvol_tag = format_rvol_tag(rvol)
    rvol_line = f"\n量能參考：{rvol_tag}" if rvol_tag else ""

    # 1. 先檢查使用者在 positions.txt 填寫的真實成交部位（最高優先，依真實成本價判定）
    seen_manual = notified_manual_keys if notified_manual_keys is not None else set()
    sym_manual_positions = [p for p in (manual_positions or []) if p.symbol == symbol]
    manual_exits: List[Tuple[ManualPosition, Any]] = []
    manual_infos: List[Tuple[ManualPosition, str]] = []
    has_manual_short = any(p.side == "SHORT" for p in sym_manual_positions)
    for mp in sym_manual_positions:
        if mp.key() in seen_manual:
            continue
        if exit_bridge.ACTIVE_PROFILE != "legacy":
            # 啟用 --exit-profile：改用與 exit_study.py 回測相同的 exit_rules 出場規則
            dec, info = exit_bridge.evaluate_manual_exit(mp, candles, ref_price=ref_price, open_price=open_price)
            if info:
                manual_infos.append((mp, info))
        elif mp.side == "LONG":
            dec = evaluate_long_exit(curr, entry_price=mp.entry_price, vwap_ref=official_vwap)
        else:
            dec = evaluate_short_exit(curr, entry_price=mp.entry_price, vwap_ref=official_vwap)
        if dec is not None:
            manual_exits.append((mp, dec))

    # 2. 若未手動填寫該檔空單，才檢查系統自動追蹤的今日當沖空單
    short_exit = None
    if not has_manual_short and active_short is not None and curr.timestamp != active_short.entry_timestamp:
        short_exit = evaluate_short_exit(
            curr,
            entry_price=active_short.entry_price,
            vwap_ref=official_vwap,
        )

    has_any_long_exit = any(mp.side == "LONG" for mp, _ in manual_exits)
    has_any_short_exit = (short_exit is not None) or any(mp.side == "SHORT" for mp, _ in manual_exits)

    params = StrategyParams(
        a_grade_only=a_only,
        cap_b_grade_at_upper1=True,
        floor_short_at_lower2=True,
        enable_breakdown_short=False,
        enable_upper2_alert=(not upper2_already_notified) and (not has_any_long_exit),
        enable_lower2_alert=(not lower2_already_notified) and (not has_any_short_exit),
    )
    raw_signals, skip_note = evaluate_bar_signals(
        candles,
        len(candles) - 1,
        ref_price=ref_price,
        open_price=open_price,
        early_high=early_high,
        params=params,
        is_monitor_mode=True,
    )
    if skip_note and logger is not None:
        logger.info("  - %s (%s): %s", symbol, name, skip_note)

    if not raw_signals and short_exit is None and not manual_exits and not manual_infos:
        return None, []

    header = f"[{bar_time}] {name}（{symbol}）"
    if raw_signals and raw_signals[0].gap_filter_active:
        header += f"\n（註：開盤跳空 {raw_signals[0].gap_pct:+.1f}% 且早盤反覆破均價線，已自動關閉做多提醒）"

    events: List[SignalEvent] = []
    est_tp_price = round_up_tw_tick(curr.close * 1.01)
    est_short_tp_price = round_down_tw_tick(curr.close * 0.99)
    u2_tp_txt = f"／+2σ {curr.upper_2:.2f}" if curr.upper_2 > 0 else ""
    l2_tp_txt = f"／-2σ {curr.lower_2:.2f}" if curr.lower_2 > 0 else ""

    # 計算當前 K 棒量比（供持倉出場事件使用）
    if len(candles) >= 5 and any(b.volume > 0 for b in candles):
        avg3_v = sum(c.volume for c in candles[-4:-1]) / 3.0
        curr_vol_ratio = (curr.volume / avg3_v) if avg3_v > 0 else 1.0
    else:
        curr_vol_ratio = 1.0

    # --- A. 最高優先：使用者真實部位（positions.txt）出場通知 ---
    for mp, dec in manual_exits:
        if mp.side == "LONG":
            est_gross_twd = (curr.close - mp.entry_price) * mp.shares
            dir_code = "LONG_EXIT"
            side_zh = "多單"
            action_zh = "賣出平倉"
            band_ref = f"VWAP {official_vwap:.2f} / +2σ {curr.upper_2:.2f}"
        else:
            est_gross_twd = (mp.entry_price - curr.close) * mp.shares
            dir_code = "SHORT_COVER"
            side_zh = "空單"
            action_zh = "買進回補"
            band_ref = f"VWAP {official_vwap:.2f} / -2σ {curr.lower_2:.2f}"

        icon = "💰" if dec.action == "TAKE_PROFIT" else "🛑"
        stage_zh = "停利出場" if dec.action == "TAKE_PROFIT" else "停損出場"
        manual_body = (
            f"{icon}【真實部位｜{side_zh}{action_zh}（{stage_zh}）】\n"
            f"觸發原因：{dec.signal_type}\n"
            f"你的成本 {mp.entry_price:.2f}（{mp.shares:,} 股） → 現價 {curr.close:.2f}（預估毛損益 {est_gross_twd:+,.0f} 元 / {dec.pnl_pct:+.2f}%）\n"
            f"操作提醒：請於券商介面手動執行「{action_zh}」（{band_ref}）；平倉後請將此行從 positions.txt 移除或加 #{rvol_line}"
        )
        events.append(
            SignalEvent(
                bar_time=bar_time,
                bar_timestamp=curr.timestamp,
                symbol=symbol,
                name=name,
                direction=dir_code,
                signal_type=f"真實部位｜{dec.signal_type}",
                close=curr.close,
                chg_pct=chg_pct,
                vwap=official_vwap,
                vol_ratio=curr_vol_ratio,
                gap_pct=gap_pct,
                gap_filter_active=False,
                message=f"{header}\n{manual_body}",
            )
        )

    # --- A2. 啟用 --exit-profile 時的持倉提醒（初始停損、停損上移；非出場）---
    for mp, info in manual_infos:
        side_zh = "多單" if mp.side == "LONG" else "空單"
        events.append(
            SignalEvent(
                bar_time=bar_time,
                bar_timestamp=curr.timestamp,
                symbol=symbol,
                name=name,
                direction="POSITION_INFO",
                signal_type="持倉提醒｜出場規則",
                close=curr.close,
                chg_pct=chg_pct,
                vwap=official_vwap,
                vol_ratio=curr_vol_ratio,
                gap_pct=gap_pct,
                gap_filter_active=False,
                message=f"{header}\n📌【持倉提醒｜{side_zh} 成本 {mp.entry_price:.2f}】\n{info}",
            )
        )

    # --- B. 系統自動追蹤空單之買進回補（停利／停損）訊號 ---
    if short_exit is not None and active_short is not None:
        if short_exit.action == "TAKE_PROFIT":
            cover_body = (
                f"💰【空單買進回補｜停利出場】\n"
                f"觸發原因：{short_exit.signal_type}\n"
                f"原放空參考價 {active_short.entry_price:.2f}（{active_short.entry_time}） → 現價 {curr.close:.2f}（預估毛獲利 {short_exit.pnl_pct:+.2f}%）\n"
                f"操作提醒：建議於券商下單介面執行「買進回補」落袋為安（VWAP {official_vwap:.2f} / -2σ {curr.lower_2:.2f}）{rvol_line}"
            )
        else:
            cover_body = (
                f"🛑【空單買進回補｜停損出場】\n"
                f"觸發原因：{short_exit.signal_type}\n"
                f"原放空參考價 {active_short.entry_price:.2f}（{active_short.entry_time}） → 現價 {curr.close:.2f}（預估毛損益 {short_exit.pnl_pct:+.2f}%）\n"
                f"操作提醒：空方慣性已破（VWAP {official_vwap:.2f}），建議依紀律立即「買進回補」停損，勿凹單攤平{rvol_line}"
            )
        events.append(
            SignalEvent(
                bar_time=bar_time,
                bar_timestamp=curr.timestamp,
                symbol=symbol,
                name=name,
                direction="SHORT_COVER",
                signal_type=short_exit.signal_type,
                close=curr.close,
                chg_pct=chg_pct,
                vwap=official_vwap,
                vol_ratio=curr_vol_ratio,
                gap_pct=gap_pct,
                gap_filter_active=False,
                message=f"{header}\n{cover_body}",
            )
        )

    for rs in raw_signals:
        # 已有追蹤中空單（或本根剛觸發空單買進回補）時，不同步重複發送新做空開倉訊號以免指令矛盾
        if rs.direction == "SHORT" and (active_short is not None or has_any_short_exit or has_manual_short):
            continue
        if rs.signal_type == "A級｜出量突破早盤高點":
            body_text = (
                f"🚀【A級起漲｜出量突破早盤高點】\n"
                f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）突破早盤高 {early_high:.2f}，量比 {rs.vol_ratio:.1f}x｜振幅 {rs.dyn_range_pct:.1f}%\n"
                f"停利預估價：{est_tp_price:.2f}（+1.0%{u2_tp_txt}）｜防守停損：VWAP {official_vwap:.2f} 或本根低點 {curr.low:.2f}\n"
                f"部位參考：單批固定部位（勿追高加碼，每檔每日限 1 筆，未破 VWAP 可抱至 +2σ 或 13:15）{rvol_line}"
            )
        elif rs.signal_type == "B級｜回踩均價線轉強":
            u1_txt = f"｜+1σ {curr.upper_1:.2f}" if curr.upper_1 > 0 else ""
            body_text = (
                f"📈【B級起漲｜回踩均價線轉強】\n"
                f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）站穩 VWAP {official_vwap:.2f}{u1_txt}，量比 {rs.vol_ratio:.1f}x｜振幅 {rs.dyn_range_pct:.1f}%\n"
                f"停利預估價：{est_tp_price:.2f}（+1.0%{u2_tp_txt}）｜防守停損：VWAP {official_vwap:.2f} 或前低 {prev.low:.2f}\n"
                f"部位參考：僅建議第一批試單，勿追高加碼（未破 VWAP 可抱至 +2σ 或 13:15）{rvol_line}"
            )
        elif rs.signal_type == "帶量跌破均價線":
            body_text = (
                f"🔻【起跌警訊｜帶量跌破均價線】\n"
                f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）跌破 VWAP {official_vwap:.2f}，量比 {rs.vol_ratio:.1f}x\n"
                f"操作提醒：多單照紀律停損，勿向下攤平{rvol_line}"
            )
        elif rs.signal_type == "反彈不過均價線續殺":
            in_short_entry_window = (not bar_time) or (bar_time <= params.short_end_hhmm)
            if in_short_entry_window:
                repeat_note = "\n（註：本檔今日已發過做空訊號，依紀律建議每檔每日限做 1 筆）" if short_already_traded_today else ""
                body_text = (
                    f"🔻【做空訊號（先賣）｜反彈不過均價線續殺】\n"
                    f"放空參考價 {curr.close:.2f}（{chg_pct:+.2f}%）受壓於 VWAP {official_vwap:.2f} 下方，跌破前低 {prev.low:.2f}｜振幅 {rs.dyn_range_pct:.1f}%\n"
                    f"空單停利參考：{est_short_tp_price:.2f}（-1.0%{l2_tp_txt}）｜停損回補：站回 VWAP {official_vwap:.2f} 或前高 {prev.high:.2f}\n"
                    f"部位參考：單批固定部位（勿追空加碼，請確認券商可現股當沖先賣）；後續觸及停損／停利將自動推播「空單買進回補」{repeat_note}{rvol_line}"
                )
            else:
                body_text = (
                    f"⚠️【多單轉弱警訊｜反彈不過均價線（{params.short_end_hhmm} 後不新開空單）】\n"
                    f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）受壓於 VWAP {official_vwap:.2f} 下方，跌破前低 {prev.low:.2f}\n"
                    f"操作提醒：持有多單請照紀律離場，尾盤時段不建議新開空單{rvol_line}"
                )
        elif rs.signal_type == "高檔爆量長上影線":
            body_text = (
                f"⚡【多單警戒｜高檔爆量長上影線（非放空進場點，僅供多單鎖利）】\n"
                f"高點 {curr.high:.2f} 壓回至 {curr.close:.2f}，量比 {rs.vol_ratio:.1f}x\n"
                f"操作提醒：持有多單留意獲利了結，跌破本根低點 {curr.low:.2f} 易反轉{rvol_line}"
            )
        elif rs.signal_type == "低檔爆量長下影線":
            body_text = (
                f"⚡【空單警戒｜低檔爆量長下影線（非做多買點，僅供空單鎖利）】\n"
                f"低點 {curr.low:.2f} 拉回至 {curr.close:.2f}，量比 {rs.vol_ratio:.1f}x\n"
                f"操作提醒：下方買盤承接強，持有空單留意「買進回補」鎖利（此非正式做多進場訊號），突破本根高點 {curr.high:.2f} 易反彈{rvol_line}"
            )
        elif rs.signal_type == "+2σ過熱帶｜分批停利參考":
            body_text = (
                f"🎯【+2σ 過熱帶｜分批停利參考】\n"
                f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）已達均價線上方 2 倍標準差（VWAP {official_vwap:.2f} / +2σ {curr.upper_2:.2f}）\n"
                f"操作提醒：禁止追多，持有部位可評估分批落袋{rvol_line}"
            )
        elif rs.signal_type == "-2σ過冷帶｜空單分批停利參考":
            body_text = (
                f"🎯【-2σ 過冷帶｜空單分批停利參考】\n"
                f"收盤 {curr.close:.2f}（{chg_pct:+.2f}%）已達均價線下方 2 倍標準差（VWAP {official_vwap:.2f} / -2σ {curr.lower_2:.2f}）\n"
                f"操作提醒：禁止追空，持有空單可評估「買進回補」落袋{rvol_line}"
            )
        else:
            body_text = f"【{rs.signal_type}】收盤 {curr.close:.2f} / VWAP {official_vwap:.2f}"

        events.append(
            SignalEvent(
                bar_time=bar_time,
                bar_timestamp=curr.timestamp,
                symbol=symbol,
                name=name,
                direction=rs.direction,
                signal_type=rs.signal_type,
                close=curr.close,
                chg_pct=chg_pct,
                vwap=official_vwap,
                vol_ratio=rs.vol_ratio,
                gap_pct=rs.gap_pct,
                gap_filter_active=rs.gap_filter_active,
                message=f"{header}\n{body_text}",
            )
        )

    return curr.timestamp, events


def call_with_retry(
    func: Callable[[], T],
    *,
    action_label: str,
    reconnect_fn: Optional[Callable[[], None]] = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
    logger: Optional[logging.Logger] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """
    針對富邦行情 API 呼叫提供 429 限速 / 5xx / 連線異常的指數退避重試，
    並於 401/403 認證失效或連續連線錯誤時自動觸發重連。
    """
    log = logger or logging.getLogger("fubon_vwap_monitor")
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            status_code = getattr(exc, "status_code", None)

            if status_code in (401, 403):
                log.warning(
                    "[%s] 認證或權杖失效（HTTP %s），嘗試重新登入（第 %d/%d 次）",
                    action_label,
                    status_code,
                    attempt + 1,
                    max_retries + 1,
                )
                if reconnect_fn and attempt < max_retries:
                    reconnect_fn()
                    sleep_fn(1.0)
                    continue
                raise

            if status_code == 429 or (isinstance(status_code, int) and status_code >= 500):
                if attempt >= max_retries:
                    raise
                delay = base_delay * (2 ** attempt)
                log.warning(
                    "[%s] API 回傳 HTTP %s，%.1f 秒後重試（第 %d/%d 次）",
                    action_label,
                    status_code,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(delay)
                continue

            if isinstance(status_code, int) and 400 <= status_code < 500:
                # 400 / 404 等請求錯誤不重試
                raise

            # 其他網路／連線例外
            if attempt >= max_retries:
                raise
            delay = base_delay * (2 ** attempt)
            log.warning(
                "[%s] 連線或執行例外：%s，%.1f 秒後重試（第 %d/%d 次）",
                action_label,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            if reconnect_fn and attempt >= 1:
                try:
                    reconnect_fn()
                except Exception as recon_err:
                    log.error("[%s] 自動重連失敗：%s", action_label, recon_err)
            sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


class FubonMarketSession:
    """管理富邦新一代 API 行情連線與斷線重連（嚴格僅限行情查詢，不啟用下單）。"""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self.fubon_id = get_env_required("FUBON_ID")
        self.fubon_pw = get_env_required("FUBON_PASSWORD")
        self.cert_path = get_env_required("FUBON_CERT_PATH")
        self.cert_pw = get_env_required("FUBON_CERT_PASSWORD")
        self.sdk: Any = None
        self.rest_stock: Any = None
        self.stock_account: Any = None

    def connect(self) -> None:
        from fubon_neo.sdk import FubonSDK

        if not Path(self.cert_path).exists():
            raise FileNotFoundError(f"找不到富邦憑證檔案：{self.cert_path}")

        self.logger.info("正在登入富邦新一代 API（唯讀行情與成交查詢，無下單功能）...")
        sdk = None
        for attempt in range(3):
            try:
                sdk = FubonSDK()
                break
            except Exception as exc:
                if "IO error" in str(exc) and attempt < 2:
                    self.logger.warning("富邦伺服器連線初始化瞬斷（%s），2 秒後重試（第 %d/2 次）...", exc, attempt + 1)
                    time.sleep(2.0)
                    continue
                raise
        assert sdk is not None
        login_res = sdk.login(self.fubon_id, self.fubon_pw, self.cert_path, self.cert_pw)
        if not getattr(login_res, "is_success", False):
            raise RuntimeError(f"富邦 API 登入失敗：{login_res}")
        accounts = list(getattr(login_res, "data", None) or [])
        self.stock_account = pick_stock_account(accounts)

        for attempt in range(3):
            try:
                sdk.init_realtime()
                break
            except Exception as exc:
                err_s = str(exc)
                if ("Dns Failed" in err_s or "IO error" in err_s or "11001" in err_s) and attempt < 2:
                    self.logger.warning("富邦行情授權初始化瞬斷（%s），2 秒後重試（第 %d/2 次）...", exc, attempt + 1)
                    time.sleep(2.0)
                    continue
                raise
        self.sdk = sdk
        self.rest_stock = sdk.marketdata.rest_client.stock
        self.logger.info("富邦行情連線初始化完成。")

    def reconnect(self) -> None:
        self.logger.warning("正在重新建立富邦 API 行情連線...")
        self.logout()
        self.connect()

    def logout(self) -> None:
        if self.sdk is not None:
            try:
                self.sdk.logout()
            except Exception:
                pass
            try:
                if hasattr(self.sdk, "shutdown"):
                    self.sdk.shutdown()
            except Exception:
                pass
            finally:
                self.sdk = None
                self.rest_stock = None
                self.stock_account = None

    def fetch_today_fills(self, date_str: str) -> Optional[List[Dict[str, Any]]]:
        """唯讀查詢當日成交明細（filled_history）；失敗時回傳 None 以避免誤清 positions.txt。"""
        if self.sdk is None or self.stock_account is None:
            return None
        ymd = date_str.replace("-", "")
        try:
            res = call_with_retry(
                lambda: self.sdk.stock.filled_history(self.stock_account, ymd, ymd),
                action_label=f"filled_history:{ymd}",
                reconnect_fn=self.reconnect,
                logger=self.logger,
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("[部位同步] 查詢當日成交失敗（本輪略過不更動 %s）：%s", DEFAULT_POSITIONS_PATH.name, exc)
            return None
        if not getattr(res, "is_success", False):
            self.logger.warning("[部位同步] 當日成交 API 回傳失敗：%s", getattr(res, "message", res))
            return None
        items = list(getattr(res, "data", None) or [])
        return [fill_to_row(x) for x in items]

    def fetch_quote(self, symbol: str) -> dict:
        raw = call_with_retry(
            lambda: self.rest_stock.intraday.quote(symbol=symbol),
            action_label=f"quote:{symbol}",
            reconnect_fn=self.reconnect,
            logger=self.logger,
        )
        return as_dict(raw)

    def fetch_candles(self, symbol: str) -> dict:
        raw = call_with_retry(
            lambda: self.rest_stock.intraday.candles(symbol=symbol, timeframe="5", sort="asc"),
            action_label=f"candles:{symbol}",
            reconnect_fn=self.reconnect,
            logger=self.logger,
        )
        return as_dict(raw)

    def fetch_candles_1m(self, symbol: str) -> dict:
        raw = call_with_retry(
            lambda: self.rest_stock.intraday.candles(symbol=symbol, timeframe="1", sort="asc"),
            action_label=f"candles1m:{symbol}",
            reconnect_fn=self.reconnect,
            logger=self.logger,
        )
        return as_dict(raw)


def dump_raw_payload(symbol: str, quote: dict, candles_resp: dict, logger: logging.Logger) -> None:
    """印出富邦 API 實際回傳結構，供 Phase 1 欄位驗證使用。"""
    raw_bars = candles_resp.get("data", []) if isinstance(candles_resp, dict) else []
    sample_bars = raw_bars[:2] + (["..."] if len(raw_bars) > 4 else []) + raw_bars[-2:] if raw_bars else []
    summary = {
        "symbol": symbol,
        "quote_keys": sorted(quote.keys()),
        "quote_key_fields": {
            k: quote.get(k)
            for k in (
                "symbol",
                "name",
                "referencePrice",
                "previousClose",
                "openPrice",
                "highPrice",
                "lowPrice",
                "closePrice",
                "avgPrice",
                "lastUpdated",
            )
            if k in quote
        },
        "candles_top_keys": sorted(candles_resp.keys()),
        "candles_count": len(raw_bars),
        "candles_sample": sample_bars,
    }
    logger.info("[RAW DUMP] %s\n%s", symbol, json.dumps(summary, ensure_ascii=False, indent=2, default=str))


def check_watchlist_once(
    session: FubonMarketSession,
    watchlist: List[str],
    line_token: str,
    line_user_id: str,
    last_notified: Dict[str, str],
    stats: Dict[str, int],
    *,
    dry_run: bool = False,
    dump_raw: bool = False,
    win_notify: bool = True,
    telegram_notify: bool = True,
    a_only: bool = False,
    rvol_baseline: Optional[Dict[str, Dict[str, float]]] = None,
    upper2_notified: Optional[Set[str]] = None,
    lower2_notified: Optional[Set[str]] = None,
    active_shorts: Optional[Dict[str, ActiveShortPosition]] = None,
    short_traded_today: Optional[Set[str]] = None,
    manual_positions: Optional[List[ManualPosition]] = None,
    notified_manual_keys: Optional[Set[Tuple[str, str, float]]] = None,
    symbol_meta_cache: Optional[Dict[str, Tuple[str, float]]] = None,
    logger: logging.Logger,
) -> Tuple[int, int]:
    """
    檢查清單內（與 positions.txt 真實部位內）所有標的之最新 5 分 K，觸發訊號即推播並寫入 CSV。
    同時追蹤 positions.txt 真實成交成本與系統空單，於達停利／停損條件時自動推播出場通知。
    回傳：(成功查詢標的數, 失敗標的數)
    """
    manual_list = manual_positions or []
    symbols_to_check = list(dict.fromkeys(list(watchlist) + [p.symbol for p in manual_list]))
    logger.info("開始檢查 %d 檔標的：%s", len(symbols_to_check), ", ".join(symbols_to_check))
    success_count = 0
    error_count = 0
    u2_seen = upper2_notified if upper2_notified is not None else set()
    l2_seen = lower2_notified if lower2_notified is not None else set()
    shorts_map = active_shorts if active_shorts is not None else {}
    shorts_done = short_traded_today if short_traded_today is not None else set()
    manual_seen = notified_manual_keys if notified_manual_keys is not None else set()
    rvol_map = rvol_baseline or {}

    for symbol in symbols_to_check:
        try:
            quote = session.fetch_quote(symbol)
            candles_resp = session.fetch_candles(symbol)

            if dump_raw:
                dump_raw_payload(symbol, quote, candles_resp, logger)

            raw_bars = candles_resp.get("data", []) if isinstance(candles_resp, dict) else []
            candles = parse_candles_with_vwap(raw_bars)
            now_dt = datetime.now(TZ_TAIPEI)
            completed_candles = select_completed_candles(candles, now_dt)

            cum_vol = sum(b.volume for b in completed_candles)
            latest_hhmm = (completed_candles[-1].time or extract_hhmm(completed_candles[-1].timestamp)) if completed_candles else now_dt.strftime("%H:%M")
            rvol_val = calc_rvol(symbol, latest_hhmm, cum_vol, rvol_map)

            name = str(quote.get("name") or symbol)
            if symbol_meta_cache is not None:
                ref_p = float(quote.get("referencePrice") or quote.get("previousClose") or 0)
                symbol_meta_cache[symbol] = (name, ref_p)
            sig_ts, events = evaluate_signals(
                symbol,
                name,
                quote,
                completed_candles,
                a_only=a_only,
                rvol=rvol_val,
                upper2_already_notified=(symbol in u2_seen),
                lower2_already_notified=(symbol in l2_seen),
                active_short=shorts_map.get(symbol),
                short_already_traded_today=(symbol in shorts_done),
                manual_positions=manual_list,
                notified_manual_keys=manual_seen,
                logger=logger,
            )
            success_count += 1

            has_manual_exit_ev = any(ev.signal_type.startswith("真實部位｜") for ev in events)
            if sig_ts and events and (last_notified.get(symbol) != sig_ts or has_manual_exit_ev):
                full_msg = "\n\n".join(ev.message for ev in events)
                logger.info("-> 觸發 %d 筆訊號：\n%s", len(events), full_msg)

                sent_line = send_line_message(
                    full_msg,
                    line_token,
                    line_user_id,
                    dry_run=dry_run,
                    logger=logger,
                )
                sent_tg = (
                    send_telegram_message(full_msg, dry_run=dry_run, logger=logger)
                    if telegram_notify
                    else False
                )
                sent = sent_line or sent_tg
                if win_notify:
                    first_ev = events[0]
                    win_title = f"[{first_ev.bar_time}] {first_ev.name}（{first_ev.symbol}）｜{first_ev.signal_type}"
                    if first_ev.direction == "LONG":
                        tp_part = f"｜停利預估 {round_up_tw_tick(first_ev.close * 1.01):.2f}"
                    elif first_ev.direction == "SHORT":
                        tp_part = f"｜先賣停利 {round_down_tw_tick(first_ev.close * 0.99):.2f}"
                    elif first_ev.direction == "SHORT_COVER":
                        tp_part = "｜請執行買進回補"
                    elif first_ev.direction == "LONG_EXIT":
                        tp_part = "｜請執行賣出平倉"
                    else:
                        tp_part = ""
                    rvol_part = f"｜RVOL {rvol_val:.2f}x" if rvol_val is not None else ""
                    win_body = (
                        f"收盤 {first_ev.close:.2f}（{first_ev.chg_pct:+.2f}%）{tp_part}｜"
                        f"VWAP {first_ev.vwap:.2f}｜量比 {first_ev.vol_ratio:.1f}x{rvol_part}"
                    )
                    send_windows_notification(win_title, win_body, logger=logger)
                csv_path = append_signals_to_csv(events, line_sent=sent, now_dt=now_dt)
                logger.info("-> 已寫入複盤紀錄：%s", csv_path.name)

                for ev in events:
                    stats[ev.direction] = stats.get(ev.direction, 0) + 1
                    if ev.signal_type.startswith("真實部位｜"):
                        for mp in manual_list:
                            if mp.symbol == symbol and (
                                (mp.side == "LONG" and ev.direction == "LONG_EXIT")
                                or (mp.side == "SHORT" and ev.direction == "SHORT_COVER")
                            ):
                                manual_seen.add(mp.key())
                    if ev.signal_type == "+2σ過熱帶｜分批停利參考":
                        u2_seen.add(symbol)
                    elif ev.signal_type == "-2σ過冷帶｜空單分批停利參考":
                        l2_seen.add(symbol)
                    elif ev.direction == "SHORT_COVER":
                        shorts_map.pop(symbol, None)
                        if "-2σ" in ev.signal_type:
                            l2_seen.add(symbol)
                    elif ev.direction == "LONG_EXIT":
                        if "+2σ" in ev.signal_type:
                            u2_seen.add(symbol)
                    elif (
                        ev.direction == "SHORT"
                        and ev.bar_time <= StrategyParams().short_end_hhmm
                        and symbol not in shorts_done
                        and symbol not in shorts_map
                    ):
                        shorts_map[symbol] = ActiveShortPosition(
                            entry_time=ev.bar_time,
                            entry_timestamp=ev.bar_timestamp,
                            entry_price=ev.close,
                            entry_vwap=ev.vwap,
                        )
                        shorts_done.add(symbol)

                if sent or dry_run:
                    last_notified[symbol] = sig_ts
            else:
                latest_bar = completed_candles[-1] if completed_candles else None
                latest_p = latest_bar.close if latest_bar else 0.0
                latest_v = latest_bar.vwap if latest_bar else 0.0
                latest_u1 = latest_bar.upper_1 if latest_bar else 0.0
                latest_u2 = latest_bar.upper_2 if latest_bar else 0.0
                latest_l2 = latest_bar.lower_2 if latest_bar else 0.0
                rvol_s = f" | RVOL {rvol_val:.2f}x" if rvol_val is not None else ""
                bar_count = len(completed_candles)
                logger.info(
                    "  - %s (%s): 已收定 %d 根5分K | 收 %.2f / VWAP %.2f (+1σ %.2f / +2σ %.2f / -2σ %.2f)%s（無新訊號）",
                    symbol,
                    name,
                    bar_count,
                    latest_p,
                    latest_v,
                    latest_u1,
                    latest_u2,
                    latest_l2,
                    rvol_s,
                )

        except Exception as exc:
            error_count += 1
            status_code = getattr(exc, "status_code", None)
            if status_code is not None:
                resp_text = getattr(exc, "response_text", str(exc))
                logger.error("  [行情 API 錯誤] %s: HTTP %s %s", symbol, status_code, resp_text)
            else:
                logger.error("  [例外錯誤] %s: %s", symbol, exc)

    return success_count, error_count


def check_1m_vol_spikes_once(
    session: FubonMarketSession,
    symbols: Sequence[str],
    line_token: str,
    line_user_id: str,
    last_bar_ts: Dict[str, str],
    last_sent_dt: Dict[str, datetime],
    stats: Dict[str, int],
    *,
    symbol_meta_cache: Optional[Dict[str, Tuple[str, float]]] = None,
    multiplier: float = 5.0,
    min_volume: float = 300.0,
    baseline_mode: str = "prev5",
    day_avg_multiplier: float = 3.0,
    cooldown_minutes: int = 15,
    dry_run: bool = False,
    win_notify: bool = True,
    telegram_notify: bool = True,
    now_dt: Optional[datetime] = None,
    logger: logging.Logger,
) -> int:
    """每分鐘檢查已收定 1 分 K 是否爆量；具冷卻防洗版，寫入 CSV（direction=WARN）。回傳本輪推播筆數。"""
    unique_syms = list(dict.fromkeys(symbols))
    meta = symbol_meta_cache if symbol_meta_cache is not None else {}
    triggered = 0

    for symbol in unique_syms:
        try:
            resp = session.fetch_candles_1m(symbol)
            raw_bars = resp.get("data", []) if isinstance(resp, dict) else []
            candles = parse_candles_with_vwap(raw_bars)
            dt = now_dt or datetime.now(TZ_TAIPEI)
            completed = select_completed_1m_candles(candles, dt)
            spike = detect_1m_volume_spike(
                completed,
                multiplier=multiplier,
                min_volume=min_volume,
                baseline_mode=baseline_mode,
                day_avg_multiplier=day_avg_multiplier,
            )
            if spike is None:
                continue
            if last_bar_ts.get(symbol) == spike["bar_timestamp"]:
                continue
            prev_dt = last_sent_dt.get(symbol)
            if prev_dt is not None and (dt - prev_dt).total_seconds() < cooldown_minutes * 60:
                last_bar_ts[symbol] = spike["bar_timestamp"]
                continue

            if symbol not in meta:
                try:
                    q = session.fetch_quote(symbol)
                    meta[symbol] = (
                        str(q.get("name") or symbol),
                        float(q.get("referencePrice") or q.get("previousClose") or 0),
                    )
                except Exception:
                    meta[symbol] = (symbol, 0.0)
            name, ref_price = meta[symbol]
            msg = format_1m_volume_spike_message(symbol, name, spike, ref_price=ref_price, baseline_mode=baseline_mode)
            logger.info("-> 1分K爆量觀察：\n%s", msg)

            sent_line = send_line_message(msg, line_token, line_user_id, dry_run=dry_run, logger=logger)
            sent_tg = send_telegram_message(msg, dry_run=dry_run, logger=logger) if telegram_notify else False
            sent = sent_line or sent_tg
            if win_notify:
                send_windows_notification(
                    f"[{spike['bar_time']}] {name}（{symbol}）｜1分K爆量 {spike['vol_ratio']:.1f}x",
                    f"{spike['bar_dir']} {spike['open']:.2f}→{spike['close']:.2f}｜量 {spike['volume']:,.0f} 張",
                    logger=logger,
                )
            chg_pct = ((spike["close"] / ref_price - 1.0) * 100.0) if ref_price > 0 else 0.0
            ev = SignalEvent(
                bar_time=spike["bar_time"],
                bar_timestamp=spike["bar_timestamp"],
                symbol=symbol,
                name=name,
                direction="WARN",
                signal_type="1分K爆量觀察",
                close=spike["close"],
                chg_pct=chg_pct,
                vwap=spike["vwap"],
                vol_ratio=spike["vol_ratio"],
                gap_pct=0.0,
                gap_filter_active=False,
                message=msg,
            )
            append_signals_to_csv([ev], line_sent=sent, now_dt=dt)
            stats["WARN"] = stats.get("WARN", 0) + 1
            last_bar_ts[symbol] = spike["bar_timestamp"]
            last_sent_dt[symbol] = dt
            triggered += 1
        except Exception as exc:
            logger.warning("  [1分K爆量檢查失敗] %s: %s", symbol, exc)

    return triggered


def seconds_until_next_1min_close(now: datetime, buffer_seconds: int = 5) -> float:
    """計算距離下一分鐘整點＋buffer_seconds 秒還剩幾秒。"""
    target = now.replace(second=0, microsecond=0) + timedelta(minutes=1, seconds=buffer_seconds)
    return max(1.0, (target - now).total_seconds())


def seconds_until_next_5min_close(now: datetime, buffer_seconds: int = 5) -> float:
    """計算距離下一個 5 分鐘整點＋buffer_seconds 秒還剩幾秒。"""
    next_min = ((now.minute // 5) + 1) * 5
    target = now.replace(second=0, microsecond=0) + timedelta(minutes=next_min - now.minute)
    target = target + timedelta(seconds=buffer_seconds)
    return max(1.0, (target - now).total_seconds())


def resolve_watchlist(
    *,
    cli_watchlist: str,
    watchlist_file: str,
    env_watchlist: str,
    today_str: str,
    logger: logging.Logger,
) -> Tuple[List[str], str]:
    """
    依優先順序決定靜態監控標的清單：
      1. --watchlist 命令列參數
      2. --watchlist-file 指定檔案（須為今日產出且非空，否則自動 fallback 回 .env）
      3. .env 的 WATCHLIST
    """
    if cli_watchlist.strip():
        syms = [s.strip() for s in cli_watchlist.split(",") if s.strip()]
        return syms, "命令列 --watchlist"

    if watchlist_file.strip():
        from fubon_stock_screener import load_watchlist_file

        loaded, status_msg = load_watchlist_file(Path(watchlist_file), expected_date=today_str)
        logger.info("[清單檔案] %s", status_msg)
        if loaded:
            return loaded, f"清單檔案（{Path(watchlist_file).name}）"
        logger.warning("[清單檔案] 未取得有效今日名單，將退回使用 .env 的 WATCHLIST。")

    syms = [s.strip() for s in env_watchlist.split(",") if s.strip()]
    return syms, ".env 預設 WATCHLIST"


def sync_watchlist_if_updated(
    current_watchlist: List[str],
    watchlist_path: Path,
    *,
    today_str: str,
    last_mtime_ns: Optional[int],
    logger: logging.Logger,
) -> Tuple[List[str], List[str], List[str], Optional[int]]:
    """
    盤中熱重載 watchlist.txt：
    若檔案存在且修改時間有變動，重新讀取今日清單並去重；
    若檔案暫時為空或非今日過期名單，安全保留原清單不中斷監控。
    回傳：(最新清單, 新增代號列表, 移除代號列表, 最新 mtime_ns)
    """
    if not watchlist_path.exists():
        return current_watchlist, [], [], last_mtime_ns

    try:
        mtime_ns = watchlist_path.stat().st_mtime_ns
    except OSError:
        return current_watchlist, [], [], last_mtime_ns

    if last_mtime_ns is not None and mtime_ns == last_mtime_ns:
        return current_watchlist, [], [], last_mtime_ns

    from fubon_stock_screener import load_watchlist_file

    loaded, status_msg = load_watchlist_file(watchlist_path, expected_date=today_str)
    if not loaded:
        logger.warning("[動態重載] 忽略無效或空白的 %s（%s），繼續沿用原本清單。", watchlist_path.name, status_msg)
        return current_watchlist, [], [], mtime_ns

    deduped = list(dict.fromkeys(loaded))
    if deduped == current_watchlist:
        return current_watchlist, [], [], mtime_ns

    added = [s for s in deduped if s not in current_watchlist]
    removed = [s for s in current_watchlist if s not in deduped]
    logger.info(
        "[動態更新清單] 偵測到 %s 變更｜新增：%s｜移除：%s｜目前監控（%d 檔）：%s",
        watchlist_path.name,
        ", ".join(added) or "無",
        ", ".join(removed) or "無",
        len(deduped),
        ", ".join(deduped),
    )
    return deduped, added, removed, mtime_ns


def run_auto_morning_screen(
    session: FubonMarketSession,
    *,
    top_n: int,
    min_early_vol: int,
    min_avg_range_20d: float = 3.5,
    allow_leveraged_etf: bool = False,
    watchlist_file: Path,
    line_token: str,
    line_user_id: str,
    dry_run: bool,
    dump_raw: bool,
    screen_now: bool,
    win_notify: bool = True,
    telegram_notify: bool = True,
    logger: logging.Logger,
) -> List[str]:
    """
    串接 fubon_stock_screener 執行早盤自動選股（複用既有富邦行情連線，不重複登入）：
      - 若目前時間早於 09:15 且未指定 --screen-now，自動等待至 09:15:05 確保早盤量能成形
      - 執行證交所盤前初篩 + 20 日均振幅高波動濾網 + 富邦全市場快照複篩
      - 寫入今日 watchlist.txt 並將選股報告推播至 LINE
    """
    from fubon_stock_screener import (
        ScreenerConfig,
        describe_screener_scope,
        format_report,
        run_intraday_screen,
        run_premarket_screen,
        save_watchlist_file,
    )

    cfg = ScreenerConfig(
        top_n=top_n,
        min_early_volume_lots=min_early_vol,
        min_avg_range_20d_pct=min_avg_range_20d,
        exclude_leveraged_inverse=not allow_leveraged_etf,
    )
    scope_desc = describe_screener_scope(cfg)
    today_str = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
    premarket_pool = None
    rvol_baseline: Dict[str, Dict[str, float]] = load_rvol_cache(today_str)
    volatility_map: Dict[str, float] = load_volatility_cache(today_str)

    # 若在 09:15 前啟動（例如 08:50 排程），利用盤前空檔預先完成盤前初篩、14 日 RVOL 與 20 日均振幅快取
    if not screen_now and datetime.now(TZ_TAIPEI) < datetime.now(TZ_TAIPEI).replace(hour=9, minute=15, second=5, microsecond=0):
        logger.info("利用盤前空檔預先執行盤前初篩、14 日 RVOL 與 20 日均振幅快取...")
        premarket_pool = run_premarket_screen(cfg, dump_raw=dump_raw)
        logger.info("盤前初篩完成：共 %d 檔符合 %s。", len(premarket_pool), scope_desc)
        if premarket_pool:
            pool_syms = [c.symbol for c in premarket_pool]
            rvol_baseline = build_or_update_rvol_cache(
                session.rest_stock,
                pool_syms,
                date_str=today_str,
                logger=logger,
            )
            if min_avg_range_20d > 0:
                volatility_map = build_or_update_volatility_cache(
                    session.rest_stock,
                    pool_syms,
                    date_str=today_str,
                    logger=logger,
                )
            logger.info(
                "盤前快取已備妥（RVOL %d 檔｜20日均振幅 %d 檔，門檻 >= %.1f%%）。",
                len(rvol_baseline),
                len(volatility_map),
                min_avg_range_20d,
            )

        while True:
            now_dt = datetime.now(TZ_TAIPEI)
            target_dt = now_dt.replace(hour=9, minute=15, second=5, microsecond=0)
            if now_dt >= target_dt:
                break
            remain = (target_dt - now_dt).total_seconds()
            logger.info("尚未到達 09:15 早盤複篩時間，等待 %.0f 秒後自動篩選...", remain)
            time.sleep(min(60.0, max(1.0, remain)))

    logger.info(
        "開始執行自動選股（證交所盤前初篩 + 20日均振 >= %.1f%% + 富邦早盤快照複篩，Top %d / 早盤量 >= %d 張）...",
        min_avg_range_20d,
        top_n,
        min_early_vol,
    )
    if premarket_pool is None:
        premarket_pool = run_premarket_screen(cfg, dump_raw=dump_raw)
        logger.info("盤前初篩完成：共 %d 檔符合 %s。", len(premarket_pool), scope_desc)
        if premarket_pool and min_avg_range_20d > 0:
            volatility_map = build_or_update_volatility_cache(
                session.rest_stock,
                [c.symbol for c in premarket_pool],
                date_str=today_str,
                logger=logger,
            )

    final_list = call_with_retry(
        lambda: run_intraday_screen(
            premarket_pool,
            cfg,
            dump_raw=dump_raw,
            rest_stock=session.rest_stock,
            rvol_baseline=rvol_baseline,
            volatility_map=volatility_map,
        ),
        action_label="auto_screen:snapshot",
        reconnect_fn=session.reconnect,
        logger=logger,
    )
    selected_symbols = [c.symbol for c in final_list[: cfg.top_n]]
    report = format_report(final_list, "intraday", cfg.top_n)
    logger.info("早盤即時複篩結果：\n%s", report)

    saved_path = save_watchlist_file(selected_symbols, mode="intraday", path=watchlist_file)
    logger.info("已寫入今日選股清單：%s -> %s", saved_path.name, ",".join(selected_symbols) or "（無符合標的）")

    send_line_message(
        report,
        line_token,
        line_user_id,
        dry_run=dry_run,
        logger=logger,
    )
    if telegram_notify:
        send_telegram_message(report, dry_run=dry_run, logger=logger)
    if win_notify:
        if selected_symbols:
            win_body = f"今日實戰觀察（{len(selected_symbols)} 檔）：{', '.join(selected_symbols)}"
        else:
            win_body = "目前無完全符合風控條件之標的，建議觀望。"
        send_windows_notification("早盤即時複篩完成", win_body, logger=logger)
    return selected_symbols


def run_auction_advisor_once(
    session: FubonSession,
    watchlist: Sequence[str],
    manual_positions: Sequence[ManualPosition],
    model: dict,
    line_token: str,
    line_user_id: str,
    *,
    as_of_date: str,
    dry_run: bool = False,
    win_notify: bool = True,
    telegram_notify: bool = True,
    logger: logging.Logger,
) -> Optional[str]:
    """
    於 13:23:30 左右（連續撮合 13:25 結束前約 90 秒）執行一次尾盤最後一盤下單時機評估。
    僅用於優化「既有買賣／平倉單」的執行時機，絕不作獨立進場訊號。
    """
    manual_syms = {p.symbol for p in manual_positions}
    symbols = list(dict.fromkeys(list(watchlist) + [p.symbol for p in manual_positions]))
    if not symbols:
        return None
    advices: List[AuctionAdvice] = []
    for sym in symbols:
        try:
            quote = session.fetch_quote(sym)
            candles_resp = session.fetch_candles(sym)
            raw_bars = candles_resp.get("data", []) if isinstance(candles_resp, dict) else []
            candles = parse_candles_with_vwap(raw_bars)
            ref_price = float(quote.get("referencePrice") or quote.get("previousClose") or 0)
            adv = score_symbol_auction(sym, candles, ref_price, model, as_of_date=as_of_date)
            if adv is not None:
                advices.append(adv)
        except Exception as exc:
            logger.warning("[尾盤顧問] %s 評估失敗（略過）：%s", sym, exc)

    msg = format_auction_advisory(advices, manual_symbols=manual_syms)
    if not msg:
        logger.info("[尾盤顧問] 評估完成（%d 檔），目前皆屬中性且無持股需提醒。", len(advices))
        return None
    logger.info("[尾盤顧問] 推播 13:23 下單時機優化參考（%d 檔評估）。", len(advices))
    print("\n" + msg + "\n")
    send_line_message(msg, line_token, line_user_id, dry_run=dry_run, logger=logger)
    if telegram_notify:
        send_telegram_message(msg, dry_run=dry_run, logger=logger)
    if win_notify:
        send_windows_notification("13:23 尾盤下單時機參考", "已更新最後一盤方向偏斜與甩尾風險，請見 Telegram。", logger=logger)
    return msg


def main() -> int:
    parser = argparse.ArgumentParser(description="富邦 Neo API 盤中 5 分 K + VWAP 監控推播")
    parser.add_argument("--once", action="store_true", help="僅執行單次檢查即結束")
    parser.add_argument("--dump-raw", action="store_true", help="印出富邦 API 原始欄位結構供驗證")
    parser.add_argument("--dry-run", action="store_true", help="不實際發送 LINE 推播（僅寫日誌與 CSV）")
    parser.add_argument("--force-run", action="store_true", help="忽略週末／休市日檢查強制執行")
    parser.add_argument("--watchlist", type=str, default="", help="臨時指定標的清單，以逗號分隔（覆蓋 .env）")
    parser.add_argument("--watchlist-file", type=str, default="", help="從選股腳本產生的 watchlist.txt 載入今日清單")
    parser.add_argument("--positions-file", type=str, default=str(DEFAULT_POSITIONS_PATH), help="真實成交部位追蹤檔（預設 positions.txt，支援盤中熱重載）")
    parser.add_argument("--auto-screen", action="store_true", help="啟動後自動於 09:15 執行早盤選股，並以結果直接接續盤中監控")
    parser.add_argument("--screen-now", action="store_true", help="搭配 --auto-screen，立即執行複篩不等到 09:15")
    parser.add_argument("--screen-top", type=int, default=5, help="搭配 --auto-screen，自動選股取前 N 檔（預設 5）")
    parser.add_argument("--screen-min-vol", type=int, default=3000, help="搭配 --auto-screen，早盤最低量門檻（張，預設 3000）")
    parser.add_argument("--screen-min-range", type=float, default=0.0, help="搭配 --auto-screen，近 20 日平均日振幅下限 %%（預設 0 關閉，符合 ETF 模式）")
    parser.add_argument("--allow-leveraged-etf", action="store_true", help="搭配 --auto-screen，允許正2/反1 槓桿與反向型 ETF（預設排除）")
    parser.add_argument("--no-1m-vol-spike", action="store_true", help="停用 1 分 K 爆量觀察提醒（預設啟用）")
    parser.add_argument("--no-sync-positions", action="store_true", help="停用每 5 分鐘從當日成交唯讀自動同步 positions.txt（預設啟用）")
    parser.add_argument("--vol-spike-mult", type=float, default=5.0, help="1 分 K 爆量倍數門檻（預設 5.0 倍）")
    parser.add_argument("--vol-spike-min-vol", type=float, default=300.0, help="1 分 K 爆量最低成交量門檻（張，預設 300）")
    parser.add_argument("--vol-spike-day-mult", type=float, default=3.0, help="當分成交量需同時達當日先前 1 分 K 均量的倍數（預設 3.0，設 0 關閉）")
    parser.add_argument("--vol-spike-baseline", choices=["prev5", "prev1"], default="prev5", help="1 分 K 爆量比較基準（預設 prev5=前5分均量，可改 prev1=前1分）")
    parser.add_argument("--vol-spike-cooldown", type=int, default=15, help="同一檔 1 分 K 爆量提醒冷卻分鐘數（預設 15）")
    parser.add_argument("--fallback-env", action="store_true", help="搭配 --auto-screen，若早盤複篩為 0 檔時改監控 .env 預設清單")
    parser.add_argument("--a-only", action="store_true", help="僅推播 A 級起漲訊號（30日實測勝率最高，仍保留起跌與轉弱警訊）")
    parser.add_argument("--no-win-notify", action="store_true", help="停用 Windows 電腦桌面通知")
    parser.add_argument("--no-line", action="store_true", help="停用 LINE 推播通知")
    parser.add_argument("--no-telegram", action="store_true", help="停用 Telegram 推播通知")
    parser.add_argument("--no-auction-advisor", action="store_true", help="停用 13:23 尾盤最後一盤下單時機優化提醒")
    parser.add_argument("--test-notify", action="store_true", help="立即發送一則 Windows 桌面測試通知即結束")
    parser.add_argument("--test-telegram", action="store_true", help="立即發送一則 Telegram 測試通知即結束")
    parser.add_argument("--scheduled", action="store_true", help="標記為 Windows 工作排程啟動（結束時不暫停等待按鍵）")
    parser.add_argument("--exit-profile", type=str, default=os.getenv("EXIT_PROFILE", "legacy"),
                        help="positions.txt 真實部位的出場規則（預設 legacy=原規則）；可選："
                             + "、".join(exit_bridge.available_profiles()) + "。請先用 exit_study.py 回測驗證再啟用")
    parser.add_argument("--cost-pct", type=float, default=float(os.getenv("EXIT_COST_PCT", "0.0024") or 0.0024),
                        help="來回交易成本比例（保本停損會涵蓋它，預設 0.0024 ≈ 2.8 折手續費＋0.15%% 稅）")
    args = parser.parse_args()

    now = datetime.now(TZ_TAIPEI)
    logger = setup_logger(now)
    active_exit = exit_bridge.configure(args.exit_profile, args.cost_pct)
    if active_exit != (args.exit_profile or "legacy").strip():
        logger.warning("[出場規則] 找不到「%s」，改用 legacy。可選：%s", args.exit_profile,
                       "、".join(exit_bridge.available_profiles()))
    logger.info("[出場規則] 真實部位出場：%s", exit_bridge.describe_active())
    if args.test_notify:
        ok = send_windows_notification(
            "台股當沖 VWAP 監控｜測試通知",
            f"桌面通知運作正常（{now.strftime('%H:%M:%S')}），盤中將同步推播至 LINE／Telegram 與電腦右下角。",
            blocking=True,
            logger=logger,
        )
        logger.info("Windows 桌面通知測試：%s", "成功" if ok else "失敗")
        return 0 if ok else 1

    if args.test_telegram:
        ok = send_telegram_message(
            f"✅【Telegram 推播測試成功】\n"
            f"時間：{now.strftime('%Y-%m-%d %H:%M:%S')} (台北時間)\n"
            f"來源：fubon_vwap_monitor.py --test-telegram",
            logger=logger,
        )
        logger.info("Telegram 推播測試：%s", "成功" if ok else "失敗（請確認 .env 的 TELEGRAM_BOT_TOKEN 與 TELEGRAM_CHAT_ID）")
        return 0 if ok else 1

    win_notify = not args.no_win_notify
    telegram_notify = (not args.no_telegram) and is_telegram_notify_enabled()
    if args.scheduled:
        logger.info("本次由 Windows 工作排程自動啟動。")

    extra_holidays = parse_date_set(os.getenv("EXTRA_HOLIDAYS", ""))
    force_trading_days = parse_date_set(os.getenv("FORCE_TRADING_DAYS", ""))
    trading_ok, day_reason = is_trading_day(now.date(), extra_holidays, force_trading_days)

    if not trading_ok and not args.force_run:
        if args.once:
            logger.warning("今日 %s 為非交易日（%s），因使用 --once 模式仍繼續單次查詢。", now.strftime("%Y-%m-%d"), day_reason)
        else:
            logger.info("今日 %s 為非交易日（%s），自動結束不啟動盤中監控。", now.strftime("%Y-%m-%d"), day_reason)
            return 0

    line_notify = (not args.no_line) and is_line_notify_enabled()
    line_token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip() if line_notify else ""
    line_user_id = os.getenv("LINE_USER_ID", "").strip() if line_notify else ""
    if not args.dry_run and not (line_token and line_user_id) and not telegram_notify:
        raise RuntimeError(
            "請至少在 .env 設定一組推播通道（LINE_CHANNEL_ACCESS_TOKEN + LINE_USER_ID 或 TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID）。"
        )
    active_channels = []
    if line_token and line_user_id:
        active_channels.append("LINE")
    if telegram_notify:
        active_channels.append("Telegram")
    if win_notify:
        active_channels.append("Windows桌面")
    logger.info("已啟用推播通道：%s", " + ".join(active_channels) if active_channels else "僅日誌")

    env_watchlist = os.getenv("WATCHLIST", "3481,2409,00631L")
    today_str = now.strftime("%Y-%m-%d")
    watchlist_path = Path(args.watchlist_file) if args.watchlist_file.strip() else (Path(__file__).resolve().parent / "watchlist.txt")
    positions_path = Path(args.positions_file) if args.positions_file.strip() else DEFAULT_POSITIONS_PATH

    session = FubonMarketSession(logger)
    last_notified: Dict[str, str] = {}
    stats: Dict[str, int] = {"LONG": 0, "LONG_EXIT": 0, "SHORT": 0, "SHORT_COVER": 0, "WARN": 0}

    try:
        session.connect()

        if args.auto_screen and not args.watchlist.strip():
            screened = run_auto_morning_screen(
                session,
                top_n=args.screen_top,
                min_early_vol=args.screen_min_vol,
                min_avg_range_20d=args.screen_min_range,
                allow_leveraged_etf=args.allow_leveraged_etf,
                watchlist_file=watchlist_path,
                line_token=line_token,
                line_user_id=line_user_id,
                dry_run=args.dry_run,
                dump_raw=args.dump_raw,
                screen_now=args.screen_now or args.once,
                win_notify=win_notify,
                telegram_notify=telegram_notify,
                logger=logger,
            )
            if screened:
                watchlist = screened
                watchlist_source = "早盤自動複篩"
            elif args.fallback_env:
                watchlist = [s.strip() for s in env_watchlist.split(",") if s.strip()]
                watchlist_source = ".env 預設 WATCHLIST（自動選股為 0 檔退回）"
                logger.warning("早盤複篩無符合標的，依 --fallback-env 退回監控：%s", ", ".join(watchlist))
            else:
                logger.info("今日早盤複篩無符合風控條件之標的，依紀律觀望並結束本次監控（若仍要監控 .env 清單請加 --fallback-env）。")
                return 0
        else:
            watchlist, watchlist_source = resolve_watchlist(
                cli_watchlist=args.watchlist,
                watchlist_file=args.watchlist_file,
                env_watchlist=env_watchlist,
                today_str=today_str,
                logger=logger,
            )

        if not watchlist:
            raise RuntimeError("WATCHLIST 為空，請至少設定一檔標的代號。")

        logger.info("監控清單來源：%s -> %s", watchlist_source, ", ".join(watchlist))

        # 載入初始真實成交部位（positions.txt）並一併補齊 RVOL 快取
        enable_pos_sync = not args.no_sync_positions
        skipped_stock_sell_logged: Set[Tuple[str, int]] = set()
        if enable_pos_sync and session.stock_account is not None:
            today_fills = session.fetch_today_fills(today_str)
            if today_fills is not None:
                open_pos, closed_sides, skipped_sells = compute_open_positions_from_today_fills(
                    today_fills, today_str=today_str
                )
                for sk_sym, sk_qty in skipped_sells:
                    if (sk_sym, sk_qty) not in skipped_stock_sell_logged:
                        logger.info("[部位同步] 略過 %s 當日非現沖賣出 %d 股（無當日買進配對，疑似賣出既有庫存）。", sk_sym, sk_qty)
                        skipped_stock_sell_logged.add((sk_sym, sk_qty))
                sync_positions_file_from_fills(
                    positions_path,
                    open_pos,
                    closed_sides,
                    today_str=today_str,
                    now_hhmm=now.strftime("%H:%M"),
                    dry_run=args.dry_run,
                    logger=logger,
                )

        manual_positions = load_positions_file(positions_path)
        pos_mtime_ns: Optional[int] = positions_path.stat().st_mtime_ns if positions_path.exists() else None
        notified_manual_keys: Set[Tuple[str, str, float]] = set()
        if manual_positions:
            pos_desc = ", ".join(
                f"{p.symbol}({'多' if p.side == 'LONG' else '空'}@{p.entry_price:.2f}x{p.shares:,}股)"
                for p in manual_positions
            )
            logger.info("已載入真實部位追蹤（%s）：%s", positions_path.name, pos_desc)

        init_symbols = list(dict.fromkeys(list(watchlist) + [p.symbol for p in manual_positions]))
        rvol_baseline = build_or_update_rvol_cache(
            session.rest_stock,
            init_symbols,
            date_str=today_str,
            logger=logger,
        )
        upper2_notified: Set[str] = set()
        lower2_notified: Set[str] = set()
        active_shorts: Dict[str, ActiveShortPosition] = {}
        short_traded_today: Set[str] = set()
        symbol_meta_cache: Dict[str, Tuple[str, float]] = {}
        vol_spike_last_bar_ts: Dict[str, str] = {}
        vol_spike_last_sent_dt: Dict[str, datetime] = {}
        enable_1m_spike = not args.no_1m_vol_spike

        if args.once:
            check_watchlist_once(
                session,
                watchlist,
                line_token,
                line_user_id,
                last_notified,
                stats,
                dry_run=args.dry_run,
                dump_raw=args.dump_raw,
                win_notify=win_notify,
                telegram_notify=telegram_notify,
                a_only=args.a_only,
                rvol_baseline=rvol_baseline,
                upper2_notified=upper2_notified,
                lower2_notified=lower2_notified,
                active_shorts=active_shorts,
                short_traded_today=short_traded_today,
                manual_positions=manual_positions,
                notified_manual_keys=notified_manual_keys,
                symbol_meta_cache=symbol_meta_cache,
                logger=logger,
            )
            if enable_1m_spike:
                check_1m_vol_spikes_once(
                    session,
                    list(watchlist) + [p.symbol for p in manual_positions],
                    line_token,
                    line_user_id,
                    vol_spike_last_bar_ts,
                    vol_spike_last_sent_dt,
                    stats,
                    symbol_meta_cache=symbol_meta_cache,
                    multiplier=args.vol_spike_mult,
                    min_volume=args.vol_spike_min_vol,
                    baseline_mode=args.vol_spike_baseline,
                    day_avg_multiplier=args.vol_spike_day_mult,
                    cooldown_minutes=args.vol_spike_cooldown,
                    dry_run=args.dry_run,
                    win_notify=win_notify,
                    telegram_notify=telegram_notify,
                    logger=logger,
                )
            return 0

        start_now = datetime.now(TZ_TAIPEI)
        logger.info("富邦盤中監控已啟動（監控時段 09:20–13:25，按 Ctrl+C 結束）...")
        spike_desc = (
            f"1分K爆量觀察：啟用（{ '前1分' if args.vol_spike_baseline == 'prev1' else '前5分均量' } ≥ {args.vol_spike_mult:g}x、當日均量 ≥ {args.vol_spike_day_mult:g}x、≥ {args.vol_spike_min_vol:g} 張、冷卻 {args.vol_spike_cooldown} 分）"
            if enable_1m_spike
            else "1分K爆量觀察：停用"
        )
        logger.info(spike_desc)
        logger.info(
            "當日成交自動同步：%s",
            "啟用（每 5 分鐘唯讀查詢 filled_history，僅寫入當日未平倉，單位：股）"
            if (enable_pos_sync and session.stock_account is not None)
            else "停用",
        )
        start_msg = (
            f"🟢【盤中監控已啟動】\n"
            f"日期：{start_now.strftime('%Y-%m-%d')}（{start_now.strftime('%H:%M:%S')}）\n"
            f"清單來源：{watchlist_source}\n"
            f"監控標的：{', '.join(watchlist)}\n"
            f"監控時段：09:20–13:25（5 分 K 策略＋{ '1 分 K 爆量觀察' if enable_1m_spike else '純 5 分 K' }）\n"
            f"安全模式：僅行情通知，無自動下單"
        )
        send_line_message(
            start_msg,
            line_token,
            line_user_id,
            dry_run=args.dry_run,
            logger=logger,
        )
        if telegram_notify:
            send_telegram_message(start_msg, dry_run=args.dry_run, logger=logger)
        if win_notify:
            send_windows_notification(
                "盤中監控已啟動",
                f"標的：{', '.join(watchlist)}（09:20–13:25，來源：{watchlist_source}）",
                logger=logger,
            )

        # 若啟動時已過 13:20，視為今日已過提醒時點，避免盤中重啟時誤發
        start_hhmm = start_now.hour * 100 + start_now.minute
        time_stop_reminded = start_hhmm >= 1320
        auction_model = None if args.no_auction_advisor else load_auction_model(DEFAULT_MODEL_PATH)
        if not args.no_auction_advisor and auction_model is None:
            logger.info("[尾盤顧問] 未找到 %s，停用 13:23 尾盤下單時機提醒（執行 closing_auction_advisor.py --train 可建立）。", DEFAULT_MODEL_PATH.name)
        elif auction_model is not None:
            meta = auction_model.get("meta") or {}
            logger.info("[尾盤顧問] 已啟用 13:23 下單時機優化提醒（OOS 方向 AUC=%s｜波動≥1%% AUC=%s）。",
                        meta.get("oos_dir_auc_non_flat"), meta.get("oos_vol_auc_1pct"))
        auction_advised = (auction_model is None) or (start_hhmm >= 1325)
        consecutive_full_failures = 0
        last_5m_slot: Optional[str] = None
        # 只要不是命令列 --watchlist 鎖死名單，盤中自動監聽 watchlist.txt 變更（存檔即生效免重開）
        enable_hot_reload = not bool(args.watchlist.strip())
        wl_mtime_ns: Optional[int] = (
            watchlist_path.stat().st_mtime_ns
            if (enable_hot_reload and watchlist_path.exists())
            else None
        )
        if enable_hot_reload:
            logger.info("已啟用盤中熱重載：隨時編輯 %s 存檔，將於下一次 5 分鐘檢查自動生效。", watchlist_path.name)

        while True:
            now = datetime.now(TZ_TAIPEI)
            hhmm = now.hour * 100 + now.minute

            if hhmm < 920:
                logger.info("尚未進入 09:20 進場觀察時段，等待中...")
                time.sleep(min(60, seconds_until_next_5min_close(now)))
                continue

            if hhmm >= 1326:
                total_signals = (
                    stats["LONG"]
                    + stats.get("LONG_EXIT", 0)
                    + stats["SHORT"]
                    + stats.get("SHORT_COVER", 0)
                    + stats["WARN"]
                )
                csv_name = f"signals_{now.strftime('%Y%m%d')}.csv"
                logger.info("已進入尾盤集合競價／收盤時段，自動結束今日監控。")
                end_msg = (
                    f"🏁【盤中監控已結束】\n"
                    f"結束時間：{now.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"今日訊號統計：共 {total_signals} 筆"
                    f"（起漲 {stats['LONG']}｜多單出場 {stats.get('LONG_EXIT', 0)}｜做空 {stats['SHORT']}｜空單回補 {stats.get('SHORT_COVER', 0)}｜警訊 {stats['WARN']}）\n"
                    f"複盤紀錄：logs/{csv_name}"
                )
                send_line_message(
                    end_msg,
                    line_token,
                    line_user_id,
                    dry_run=args.dry_run,
                    logger=logger,
                )
                if telegram_notify:
                    send_telegram_message(end_msg, dry_run=args.dry_run, logger=logger)
                if win_notify:
                    send_windows_notification(
                        "盤中監控已結束",
                        f"今日訊號共 {total_signals} 筆（多 {stats['LONG']}｜空 {stats['SHORT']}｜出場 {stats.get('LONG_EXIT', 0) + stats.get('SHORT_COVER', 0)}｜警訊 {stats['WARN']}）",
                        logger=logger,
                    )
                break

            if hhmm >= 1315 and not time_stop_reminded:
                open_lines = [
                    f"  • {p.symbol}（真實{'多單' if p.side == 'LONG' else '空單'} @ {p.entry_price:.2f} × {p.shares:,} 股）"
                    for p in manual_positions
                    if p.key() not in notified_manual_keys
                ]
                manual_short_syms = {p.symbol for p in manual_positions if p.side == "SHORT"}
                open_lines.extend(
                    f"  • {sym}（{pos.entry_time} 系統空單參考 @ {pos.entry_price:.2f}）"
                    for sym, pos in active_shorts.items()
                    if sym not in manual_short_syms
                )
                open_remind_block = (
                    "\n⚠️ 尚未平倉／回補之追蹤部位（請務必於收盤前處理，避免留倉或違約／借券費用）：\n"
                    + "\n".join(open_lines)
                    if open_lines
                    else ""
                )
                remind_msg = (
                    "⏰【13:15 尾盤平倉／空單回補提醒】\n"
                    "即將進入尾盤集合競價，請依紀律將尚未達 ±2σ 停利的當沖多空部位全數平倉／買進回補，避免留倉風險。"
                    + open_remind_block
                )
                send_line_message(
                    remind_msg,
                    line_token,
                    line_user_id,
                    dry_run=args.dry_run,
                    logger=logger,
                )
                if telegram_notify:
                    send_telegram_message(remind_msg, dry_run=args.dry_run, logger=logger)
                if win_notify:
                    open_syms = list(
                        dict.fromkeys(
                            [p.symbol for p in manual_positions if p.key() not in notified_manual_keys]
                            + list(active_shorts.keys())
                        )
                    )
                    win_1315_body = (
                        f"尚未平倉部位：{', '.join(open_syms)}，請務必於收盤前處理！"
                        if open_syms
                        else "即將進入尾盤集合競價，請依紀律將當沖部位全數平倉。"
                    )
                    send_windows_notification(
                        "13:15 尾盤平倉／空單回補提醒",
                        win_1315_body,
                        logger=logger,
                    )
                active_shorts.clear()
                time_stop_reminded = True

            if hhmm >= 1323 and not auction_advised and auction_model is not None:
                run_auction_advisor_once(
                    session,
                    watchlist,
                    manual_positions,
                    auction_model,
                    line_token,
                    line_user_id,
                    as_of_date=today_str,
                    dry_run=args.dry_run,
                    win_notify=win_notify,
                    telegram_notify=telegram_notify,
                    logger=logger,
                )
                auction_advised = True

            # 熱重載 positions.txt（隨時填寫或移除真實成交價，下個 5 分鐘立即生效）
            manual_positions, pos_changed, pos_mtime_ns = sync_positions_if_updated(
                manual_positions,
                positions_path,
                last_mtime_ns=pos_mtime_ns,
                logger=logger,
            )
            if pos_changed:
                # 保留仍在檔案中之舊部位通知紀錄，新部位自動解除去重
                active_keys = {p.key() for p in manual_positions}
                notified_manual_keys.intersection_update(active_keys)
                extra_pos_syms = [p.symbol for p in manual_positions if p.symbol not in rvol_baseline]
                if extra_pos_syms:
                    rvol_baseline = build_or_update_rvol_cache(
                        session.rest_stock,
                        extra_pos_syms,
                        date_str=today_str,
                        logger=logger,
                    )
                pos_lines = [
                    f"  • {p.symbol}｜{'做多' if p.side == 'LONG' else '放空'} @ {p.entry_price:.2f}（{p.shares:,} 股）"
                    for p in manual_positions
                ]
                pos_msg = (
                    "📌【真實部位追蹤已更新】\n"
                    + ("\n".join(pos_lines) if pos_lines else "目前無追蹤中部位（已全數清空）。")
                )
                send_line_message(pos_msg, line_token, line_user_id, dry_run=args.dry_run, logger=logger)
                if telegram_notify:
                    send_telegram_message(pos_msg, dry_run=args.dry_run, logger=logger)
                if win_notify:
                    send_windows_notification(
                        "真實部位追蹤已更新",
                        ", ".join(f"{p.symbol}({'多' if p.side == 'LONG' else '空'}@{p.entry_price:.2f})" for p in manual_positions) or "已清空部位",
                        logger=logger,
                    )

            if enable_hot_reload:
                watchlist, added_syms, removed_syms, wl_mtime_ns = sync_watchlist_if_updated(
                    watchlist,
                    watchlist_path,
                    today_str=today_str,
                    last_mtime_ns=wl_mtime_ns,
                    logger=logger,
                )
                if added_syms:
                    rvol_baseline = build_or_update_rvol_cache(
                        session.rest_stock,
                        added_syms,
                        date_str=today_str,
                        logger=logger,
                    )
                if added_syms or removed_syms:
                    reload_msg = (
                        f"🔄【盤中監控清單已即時更新】\n"
                        f"新增：{', '.join(added_syms) or '無'}｜移除：{', '.join(removed_syms) or '無'}\n"
                        f"目前監控（{len(watchlist)} 檔）：{', '.join(watchlist)}"
                    )
                    send_line_message(reload_msg, line_token, line_user_id, dry_run=args.dry_run, logger=logger)
                    if telegram_notify:
                        send_telegram_message(reload_msg, dry_run=args.dry_run, logger=logger)
                    if win_notify:
                        send_windows_notification(
                            "盤中監控清單已即時更新",
                            f"目前監控（{len(watchlist)} 檔）：{', '.join(watchlist)}",
                            logger=logger,
                        )

            curr_5m_slot = f"{now.hour:02d}:{(now.minute // 5) * 5:02d}"
            if last_5m_slot != curr_5m_slot:
                # 每 5 分鐘先唯讀查詢當日成交，把尚未出場部位同步進 positions.txt（單位：股），再熱重載
                if enable_pos_sync and session.stock_account is not None:
                    today_fills = session.fetch_today_fills(today_str)
                    if today_fills is not None:
                        open_pos, closed_sides, skipped_sells = compute_open_positions_from_today_fills(
                            today_fills, today_str=today_str
                        )
                        for sk_sym, sk_qty in skipped_sells:
                            if (sk_sym, sk_qty) not in skipped_stock_sell_logged:
                                logger.info("[部位同步] 略過 %s 當日非現沖賣出 %d 股（無當日買進配對，疑似賣出既有庫存）。", sk_sym, sk_qty)
                                skipped_stock_sell_logged.add((sk_sym, sk_qty))
                        sync_positions_file_from_fills(
                            positions_path,
                            open_pos,
                            closed_sides,
                            today_str=today_str,
                            now_hhmm=now.strftime("%H:%M"),
                            dry_run=args.dry_run,
                            logger=logger,
                        )
                    manual_positions, pos_changed, pos_mtime_ns = sync_positions_if_updated(
                        manual_positions,
                        positions_path,
                        last_mtime_ns=pos_mtime_ns,
                        logger=logger,
                    )
                    if pos_changed:
                        active_keys = {p.key() for p in manual_positions}
                        notified_manual_keys.intersection_update(active_keys)
                        extra_pos_syms = [p.symbol for p in manual_positions if p.symbol not in rvol_baseline]
                        if extra_pos_syms:
                            rvol_baseline = build_or_update_rvol_cache(
                                session.rest_stock,
                                extra_pos_syms,
                                date_str=today_str,
                                logger=logger,
                            )
                        pos_lines = [
                            f"  • {p.symbol}｜{'做多' if p.side == 'LONG' else '放空'} @ {p.entry_price:.2f}（{p.shares:,} 股）"
                            for p in manual_positions
                        ]
                        pos_msg = (
                            "📌【真實部位追蹤已更新】\n"
                            + ("\n".join(pos_lines) if pos_lines else "目前無追蹤中部位（已全數清空）。")
                        )
                        send_line_message(pos_msg, line_token, line_user_id, dry_run=args.dry_run, logger=logger)
                        if telegram_notify:
                            send_telegram_message(pos_msg, dry_run=args.dry_run, logger=logger)
                        if win_notify:
                            send_windows_notification(
                                "真實部位追蹤已更新",
                                ", ".join(f"{p.symbol}({'多' if p.side == 'LONG' else '空'}@{p.entry_price:.2f})" for p in manual_positions) or "已清空部位",
                                logger=logger,
                            )

                ok_cnt, err_cnt = check_watchlist_once(
                    session,
                    watchlist,
                    line_token,
                    line_user_id,
                    last_notified,
                    stats,
                    dry_run=args.dry_run,
                    dump_raw=args.dump_raw,
                    win_notify=win_notify,
                    telegram_notify=telegram_notify,
                    a_only=args.a_only,
                    rvol_baseline=rvol_baseline,
                    upper2_notified=upper2_notified,
                    lower2_notified=lower2_notified,
                    active_shorts=active_shorts,
                    short_traded_today=short_traded_today,
                    manual_positions=manual_positions,
                    notified_manual_keys=notified_manual_keys,
                    symbol_meta_cache=symbol_meta_cache,
                    logger=logger,
                )
                last_5m_slot = curr_5m_slot

                if ok_cnt == 0 and err_cnt > 0:
                    consecutive_full_failures += 1
                    logger.warning("本輪查詢全數失敗（連續第 %d 次）。", consecutive_full_failures)
                    if consecutive_full_failures >= 2:
                        try:
                            session.reconnect()
                            consecutive_full_failures = 0
                        except Exception as recon_err:
                            logger.error("自動重連富邦 API 失敗：%s", recon_err)
                else:
                    consecutive_full_failures = 0

            if enable_1m_spike and 920 <= hhmm <= 1324:
                check_1m_vol_spikes_once(
                    session,
                    list(watchlist) + [p.symbol for p in manual_positions],
                    line_token,
                    line_user_id,
                    vol_spike_last_bar_ts,
                    vol_spike_last_sent_dt,
                    stats,
                    symbol_meta_cache=symbol_meta_cache,
                    multiplier=args.vol_spike_mult,
                    min_volume=args.vol_spike_min_vol,
                    baseline_mode=args.vol_spike_baseline,
                    day_avg_multiplier=args.vol_spike_day_mult,
                    cooldown_minutes=args.vol_spike_cooldown,
                    dry_run=args.dry_run,
                    win_notify=win_notify,
                    telegram_notify=telegram_notify,
                    logger=logger,
                )

            after_now = datetime.now(TZ_TAIPEI)
            wait_sec = seconds_until_next_5min_close(after_now, buffer_seconds=5)
            if enable_1m_spike:
                wait_sec = min(wait_sec, seconds_until_next_1min_close(after_now, buffer_seconds=5))
            # 確保在 13:25 連續撮合結束前約 90 秒（13:23:30）準時喚醒發送尾盤下單時機優化提醒
            if auction_model is not None and not auction_advised:
                target_adv = after_now.replace(hour=13, minute=23, second=30, microsecond=0)
                if after_now < target_adv:
                    wait_sec = min(wait_sec, max(5, (target_adv - after_now).total_seconds()))
            time.sleep(wait_sec)

    except KeyboardInterrupt:
        logger.info("已手動停止監控。")
    finally:
        session.logout()

    return 0


if __name__ == "__main__":
    sys.exit(main())

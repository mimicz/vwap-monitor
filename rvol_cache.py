#!/usr/bin/env python3
"""
RVOL（同時段相對量能）14 日歷史基準快取模組 (rvol_cache.py)
==========================================================================
用途：
  - 盤前（如 08:50 排程啟動後）批次抓取候選標的近 14 個交易日 5 分 K，
    計算每個 5 分鐘時間點（09:00–13:25）的累計平均成交量，存成 cache/rvol_baseline_YYYYMMDD.json
  - 盤中巡檢與早盤複篩直接讀本地 JSON，零額外歷史 API 呼叫
  - 依 128 樣本實測結論，RVOL 預設作為「量能判讀參考標籤」顯示，不強制封鎖買點
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

TZ_TAIPEI = ZoneInfo("Asia/Taipei")
CACHE_DIR = Path(__file__).resolve().parent / "cache"


def get_rvol_cache_path(date_str: Optional[str] = None, cache_dir: Path = CACHE_DIR) -> Path:
    d_str = (date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")).replace("-", "")
    return cache_dir / f"rvol_baseline_{d_str}.json"


def compute_baseline_from_raw_bars(
    raw_bars: List[dict],
    *,
    exclude_date: str,
    lookback_days: int = 14,
) -> Dict[str, float]:
    """
    從富邦 historical.candles(timeframe="5") 的原始列表計算各 5 分鐘時點之
    近 lookback_days 個交易日累計成交量平均值。
    """
    by_day: Dict[str, List[tuple[str, float]]] = {}
    for item in raw_bars:
        if not isinstance(item, dict):
            continue
        ts = str(item.get("date") or "")
        if len(ts) < 16:
            continue
        d_str = ts[:10]
        if d_str >= exclude_date:
            continue
        hhmm = ts[11:16]
        vol = float(item.get("volume") or 0)
        by_day.setdefault(d_str, []).append((hhmm, vol))

    sorted_days = sorted(by_day.keys())[-lookback_days:]
    if not sorted_days:
        return {}

    slot_totals: Dict[str, List[float]] = {}
    for d_str in sorted_days:
        day_items = sorted(by_day[d_str], key=lambda x: x[0])
        cum = 0.0
        for hhmm, vol in day_items:
            cum += vol
            slot_totals.setdefault(hhmm, []).append(cum)

    return {
        hhmm: round(sum(vals) / len(vals), 2)
        for hhmm, vals in sorted(slot_totals.items())
        if vals
    }


def load_rvol_cache(
    date_str: Optional[str] = None,
    cache_dir: Path = CACHE_DIR,
) -> Dict[str, Dict[str, float]]:
    """讀取當日 RVOL 基準快取；若不存在或格式錯誤回傳空 dict。"""
    path = get_rvol_cache_path(date_str, cache_dir=cache_dir)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        symbols_map = payload.get("symbols", {}) if isinstance(payload, dict) else {}
        return symbols_map if isinstance(symbols_map, dict) else {}
    except Exception:
        return {}


def save_rvol_cache(
    symbols_map: Dict[str, Dict[str, float]],
    date_str: Optional[str] = None,
    cache_dir: Path = CACHE_DIR,
    lookback_days: int = 14,
) -> Path:
    """寫入當日 RVOL 基準快取 JSON。"""
    d_str = date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = get_rvol_cache_path(d_str, cache_dir=cache_dir)
    payload = {
        "date": d_str,
        "lookback_days": lookback_days,
        "generated_at": datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S"),
        "symbols": symbols_map,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_or_update_rvol_cache(
    rest_stock: Any,
    symbols: List[str],
    *,
    date_str: Optional[str] = None,
    lookback_days: int = 14,
    sleep_sec: float = 0.2,
    cache_dir: Path = CACHE_DIR,
    logger: Any = None,
) -> Dict[str, Dict[str, float]]:
    """
    對指定標的清單建立／增量補齊當日 14 日 RVOL 基準快取。
    已存在於當日快取的標的直接略過不重複呼叫 API；每檔間隔 sleep_sec 防 429 限速。
    """
    d_str = date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
    existing = load_rvol_cache(d_str, cache_dir=cache_dir)
    missing = [s for s in symbols if s not in existing or not existing.get(s)]

    if not missing:
        return existing

    end_dt = datetime.strptime(d_str, "%Y-%m-%d") - timedelta(days=1)
    # 往前推 26 個日曆日，涵蓋至少 14 個交易日且不超過富邦單次 30 天上限
    start_dt = end_dt - timedelta(days=26)
    start_s = start_dt.strftime("%Y-%m-%d")
    end_s = end_dt.strftime("%Y-%m-%d")

    updated = False
    for sym in missing:
        try:
            resp = None
            for attempt in range(3):
                try:
                    resp = rest_stock.historical.candles(
                        **{"symbol": sym, "from": start_s, "to": end_s, "timeframe": "5", "sort": "asc"}
                    )
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if (status == 429 or (isinstance(status, int) and status >= 500) or status is None) and attempt < 2:
                        time.sleep(1.5 * (2 ** attempt))
                        continue
                    raise
            raw_bars = resp.get("data", []) if isinstance(resp, dict) else []
            baseline = compute_baseline_from_raw_bars(raw_bars, exclude_date=d_str, lookback_days=lookback_days)
            if baseline:
                existing[sym] = baseline
                updated = True
        except Exception as exc:
            msg = f"[RVOL快取] 抓取 {sym} 14日基準失敗（不影響主監控）：{exc}"
            if logger is not None:
                logger.warning(msg)
            else:
                print(msg)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if updated:
        save_rvol_cache(existing, date_str=d_str, cache_dir=cache_dir, lookback_days=lookback_days)

    return existing


def calc_rvol(
    symbol: str,
    hhmm: str,
    today_cum_vol: float,
    baseline_map: Dict[str, Dict[str, float]],
) -> Optional[float]:
    """依當下時間 HH:MM（向下對齊 5 分 K 時點）與今日累計成交量計算 RVOL 倍數。"""
    if today_cum_vol <= 0 or symbol not in baseline_map:
        return None
    sym_base = baseline_map.get(symbol) or {}
    if not sym_base:
        return None

    # 找 <= hhmm 最接近的 5 分 K 時點
    eligible_slots = [t for t in sym_base.keys() if t <= hhmm]
    if not eligible_slots:
        # 若剛開盤尚未到第一個槽位，取最早一個槽位
        slot = min(sym_base.keys())
    else:
        slot = max(eligible_slots)

    avg_vol = float(sym_base.get(slot) or 0.0)
    if avg_vol <= 0:
        return None
    return round(today_cum_vol / avg_vol, 2)


def format_rvol_tag(rvol: Optional[float]) -> str:
    """產出供推播與終端顯示的 RVOL 參考標籤（不作為強制封鎖門檻）。"""
    if rvol is None:
        return ""
    if rvol >= 2.5:
        return f"🔥 RVOL {rvol:.2f}x（異常放量，留意點火／爆量換手）"
    if rvol >= 1.5:
        return f"⚡ RVOL {rvol:.2f}x（明顯放量）"
    if rvol >= 0.8:
        return f"RVOL {rvol:.2f}x（量能溫和）"
    return f"RVOL {rvol:.2f}x（量能偏縮）"


def get_volatility_cache_path(date_str: Optional[str] = None, cache_dir: Path = CACHE_DIR) -> Path:
    d_str = (date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")).replace("-", "")
    return cache_dir / f"volatility_20d_{d_str}.json"


def compute_avg_daily_range_pct(
    raw_daily_bars: List[dict],
    *,
    exclude_date: str,
    lookback_days: int = 20,
) -> Optional[float]:
    """
    由富邦 historical.candles(timeframe="D") 計算嚴格排除當日之
    近 lookback_days 個交易日平均日振幅：(high - low) / prev_close * 100%。
    """
    rows: List[tuple[str, float, float, float, float]] = []
    for item in raw_daily_bars:
        if not isinstance(item, dict):
            continue
        d_str = str(item.get("date") or "")[:10]
        if len(d_str) < 10 or d_str >= exclude_date:
            continue
        o = float(item.get("open") or 0)
        h = float(item.get("high") or 0)
        l = float(item.get("low") or 0)
        c = float(item.get("close") or 0)
        if h > 0 and l > 0 and c > 0:
            rows.append((d_str, o, h, l, c))

    rows.sort(key=lambda x: x[0])
    if not rows:
        return None

    ranges: List[float] = []
    prev_c: Optional[float] = None
    for _, o, h, l, c in rows:
        base = prev_c if (prev_c and prev_c > 0) else (o if o > 0 else c)
        if base > 0:
            ranges.append((h - l) / base * 100.0)
        prev_c = c

    recent = ranges[-lookback_days:]
    if not recent:
        return None
    return round(sum(recent) / len(recent), 2)


def load_volatility_cache(
    date_str: Optional[str] = None,
    cache_dir: Path = CACHE_DIR,
) -> Dict[str, float]:
    """讀取當日 20 日平均日振幅快取；不存在或格式錯誤回傳空 dict。"""
    path = get_volatility_cache_path(date_str, cache_dir=cache_dir)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        symbols_map = payload.get("symbols", {}) if isinstance(payload, dict) else {}
        if not isinstance(symbols_map, dict):
            return {}
        return {str(k): float(v) for k, v in symbols_map.items() if v is not None}
    except Exception:
        return {}


def save_volatility_cache(
    symbols_map: Dict[str, float],
    date_str: Optional[str] = None,
    cache_dir: Path = CACHE_DIR,
    lookback_days: int = 20,
) -> Path:
    """寫入當日 20 日平均日振幅快取 JSON。"""
    d_str = date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = get_volatility_cache_path(d_str, cache_dir=cache_dir)
    payload = {
        "date": d_str,
        "lookback_days": lookback_days,
        "generated_at": datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S"),
        "symbols": symbols_map,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def build_or_update_volatility_cache(
    rest_stock: Any,
    symbols: List[str],
    *,
    date_str: Optional[str] = None,
    lookback_days: int = 20,
    sleep_sec: float = 0.2,
    cache_dir: Path = CACHE_DIR,
    logger: Any = None,
) -> Dict[str, float]:
    """
    對指定標的清單建立／增量補齊當日 20 日平均日振幅快取（%），供選股腳本濾除低波動牛皮股。
    """
    d_str = date_str or datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d")
    existing = load_volatility_cache(d_str, cache_dir=cache_dir)
    missing = [s for s in symbols if s not in existing]
    if not missing:
        return existing

    end_dt = datetime.strptime(d_str, "%Y-%m-%d") - timedelta(days=1)
    # 往前推 42 個日曆日，確保涵蓋至少 21 個交易日（含前一日收盤基準）
    start_dt = end_dt - timedelta(days=42)
    start_s = start_dt.strftime("%Y-%m-%d")
    end_s = end_dt.strftime("%Y-%m-%d")

    updated = False
    for sym in missing:
        try:
            resp = None
            for attempt in range(3):
                try:
                    resp = rest_stock.historical.candles(
                        **{"symbol": sym, "from": start_s, "to": end_s, "timeframe": "D", "sort": "asc"}
                    )
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    if (status == 429 or (isinstance(status, int) and status >= 500) or status is None) and attempt < 2:
                        time.sleep(1.5 * (2 ** attempt))
                        continue
                    raise
            raw_d = resp.get("data", []) if isinstance(resp, dict) else []
            avg_r = compute_avg_daily_range_pct(raw_d, exclude_date=d_str, lookback_days=lookback_days)
            if avg_r is not None:
                existing[sym] = avg_r
                updated = True
        except Exception as exc:
            msg = f"[振幅快取] 抓取 {sym} 20日平均振幅失敗（不影響主流程）：{exc}"
            if logger is not None:
                logger.warning(msg)
            else:
                print(msg)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if updated:
        save_volatility_cache(existing, date_str=d_str, cache_dir=cache_dir, lookback_days=lookback_days)

    return existing

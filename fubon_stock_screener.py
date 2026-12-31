#!/usr/bin/env python3
"""
台股當沖自動選股程式 (fubon_stock_screener.py)
==========================================================================
用途：
  - 將「盤前選股＋早盤即時複篩」規則程式化，供本機或 Antigravity 每日開盤前後執行
  - 盤前模式 (--mode premarket)：免富邦金鑰，直接抓證交所 OpenAPI 篩出昨日合規候選池
  - 早盤模式 (--mode intraday) ：串接富邦新一代 API (snapshot.quotes)，於 09:15–09:20
    依即時價格、跳空幅度、早盤振幅與量能篩出今日 Top 3~5 實戰觀察名單，並可推播 LINE

內建選股規則（對應《台股當沖_盤前選股與盤中檢查清單.md》）：
  1. 股價區間       ：20.0 ~ 40.0 元（跳動 0.05 元、流動性與資金效率佳）
  2. 昨日成交量     ：>= 20,000 張（避免滑價、確保停損砍得掉）
  3. 排除高風險標的 ：自動排除證交所公告之「注意股」與「處置股」
  4. 排除低波動 ETF ：預設僅篩選 4 碼一般上市個股，另可透過 LEVERAGED_ETF_ALLOWLIST
                      保留高流動性槓桿 ETF（如 00631L）
  5. 早盤即時複篩   ：
     - 距漲停保留 >= 4% 空間（目前漲幅 < +6.0%）
     - 防跳空過熱過濾（開盤跳空幅度 < +3.0%）
     - 早盤偏多確認（現價 >= 平盤，且具備一定早盤振幅與量能）

安裝套件：
  pip install requests python-dotenv fubon-neo

使用範例：
  python fubon_stock_screener.py --mode premarket                     # 08:45 盤前初篩（免金鑰）
  python fubon_stock_screener.py --mode intraday                      # 09:16 早盤即時複篩（需富邦API）
  python fubon_stock_screener.py --mode intraday --notify-line        # 篩完直接推播至 LINE
  python fubon_stock_screener.py --mode intraday --save-watchlist     # 同步寫入 watchlist.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

TZ_TAIPEI = ZoneInfo("Asia/Taipei")

# 證交所公開資料端點（免金鑰）
TWSE_STOCK_DAY_ALL_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
TWSE_NOTICE_URL = "https://openapi.twse.com.tw/v1/announcement/notice"
TWSE_PUNISH_URL = "https://openapi.twse.com.tw/v1/announcement/punish"
LINE_PUSH_ENDPOINT = "https://api.line.me/v2/bot/message/push"


@dataclass
class ScreenerConfig:
    etf_only: bool = True                       # 僅篩選台股 ETF（00 開頭），設 False 可切回一般上市個股
    exclude_leveraged_inverse: bool = True      # 預設排除槓桿／反向型 ETF（正2 / 反1 / L / R，一般帳戶未簽署前無法交易）
    min_price: float = 0.0                      # 不限最低股價（<=0 代表不限制）
    max_price: float = float("inf")             # 不限最高股價（inf 或 <=0 代表不限制）
    min_prev_volume_lots: int = 20_000          # 昨日成交量下限（張）
    min_open_gap_pct: float = -3.0              # 開盤跳空下限（%），防跳空急殺過度追空
    max_open_gap_pct: float = 3.0               # 開盤跳空上限（%），防開高出貨
    max_intraday_change_pct: float = 6.0        # 目前漲幅上限（%），距漲停保留 >= 4%
    min_intraday_change_pct: float = -3.0       # 多空雙向：允許 -3.0% ~ +6.0%（含早盤轉弱可做空標的，距跌停留 >= 7%）
    min_early_volume_lots: int = 3_000          # 09:15~09:20 早盤最低量能（張）
    top_n: int = 5                              # 輸出前 N 檔觀察名單
    # ETF 波動度普遍低於個股，預設 0.0 不設硬門檻；若切回個股模式建議手動設 --min-avg-range-20d 3.5
    min_avg_range_20d_pct: float = 0.0
    # RVOL 僅作顯示參考標籤，預設不設硬門檻（min_rvol=0.0），需要時可用 --min-rvol 手動設定
    min_rvol: float = 0.0
    # 若 etf_only=False 時，可透過 --include-etf 額外放行指定 ETF
    leveraged_etf_allowlist: tuple[str, ...] = ()


@dataclass
class Candidate:
    symbol: str
    name: str
    prev_close: float
    prev_volume_lots: int
    # 以下為早盤即時欄位（盤前模式為 None）
    open_price: Optional[float] = None
    high_price: Optional[float] = None
    low_price: Optional[float] = None
    last_price: Optional[float] = None
    change_pct: Optional[float] = None
    gap_pct: Optional[float] = None
    range_pct: Optional[float] = None
    intraday_volume_lots: Optional[int] = None
    rvol: Optional[float] = None
    avg_range_20d_pct: Optional[float] = None
    score: float = 0.0


def safe_float(val: object, default: float = 0.0) -> float:
    try:
        s = str(val).replace(",", "").strip()
        if not s or s in ("--", "-", "N/A", "None"):
            return default
        return float(s)
    except (ValueError, TypeError):
        return default


def safe_int(val: object, default: int = 0) -> int:
    return int(round(safe_float(val, float(default))))


DEFAULT_WATCHLIST_PATH = Path(__file__).resolve().parent / "watchlist.txt"


def fetch_json(url: str, timeout: int = 20, max_retries: int = 2) -> List[dict]:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(1.5 * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def fetch_restricted_symbols(dump_raw: bool = False) -> Tuple[Set[str], Set[str]]:
    """從證交所 OpenAPI 取得當日注意股與處置股代號集合。"""
    notice_set: Set[str] = set()
    punish_set: Set[str] = set()

    for url, target_set, label in [
        (TWSE_NOTICE_URL, notice_set, "注意股"),
        (TWSE_PUNISH_URL, punish_set, "處置股"),
    ]:
        try:
            rows = fetch_json(url, timeout=15)
            if dump_raw:
                print(f"[RAW DUMP] TWSE {label}: count={len(rows)}, sample={json.dumps(rows[:2], ensure_ascii=False)}")
            for r in rows:
                code = str(r.get("Code") or r.get("證券代號") or "").strip()
                if code:
                    target_set.add(code)
        except Exception as exc:
            print(f"[警告] 無法取得證交所{label}名單（將繼續篩選，請人工雙重確認）：{exc}")

    return notice_set, punish_set


ETF_CODE_RE = re.compile(r"00[0-9]{2,4}[A-Z]?")


def is_leveraged_or_inverse_etf(symbol: str, name: str = "") -> bool:
    """判斷是否為台股槓桿／反向型 ETF（L/R 或名稱含正2/反1/槓桿/反向，一般帳戶未簽署前無法交易）。"""
    s = symbol.strip().upper()
    if ETF_CODE_RE.fullmatch(s) and s.endswith(("L", "R")):
        return True
    if any(k in (name or "") for k in ("正2", "反1", "槓桿", "反向")):
        return True
    return False


def _price_in_range(price: float, cfg: ScreenerConfig) -> bool:
    if price <= 0:
        return False
    if cfg.min_price > 0 and price < cfg.min_price:
        return False
    if cfg.max_price > 0 and price > cfg.max_price:
        return False
    return True


def describe_screener_scope(cfg: ScreenerConfig) -> str:
    if cfg.etf_only:
        kind = "只限 ETF（排除正2/反1）" if cfg.exclude_leveraged_inverse else "只限 ETF"
    else:
        kind = "上市一般個股"
    has_min = cfg.min_price > 0
    has_max = cfg.max_price > 0 and cfg.max_price != float("inf")
    if not has_min and not has_max:
        price_str = "不限股價"
    elif has_min and has_max:
        price_str = f"{cfg.min_price:g}~{cfg.max_price:g}元"
    elif has_min:
        price_str = f">={cfg.min_price:g}元"
    else:
        price_str = f"<={cfg.max_price:g}元"
    vol_str = f"昨量>={cfg.min_prev_volume_lots // 10000:g}萬張" if cfg.min_prev_volume_lots % 10000 == 0 else f"昨量>={cfg.min_prev_volume_lots:,}張"
    return f"{kind}、{price_str}、{vol_str}、非注意/處置股"


def is_eligible_ticker(symbol: str, cfg: ScreenerConfig, name: str = "") -> bool:
    """預設僅保留一般型台股 ETF（00 開頭且排除槓桿 L/反向 R）；若 etf_only=False 則保留 4 碼一般個股或白名單 ETF。"""
    if symbol in cfg.leveraged_etf_allowlist:
        return True
    if cfg.etf_only:
        if not ETF_CODE_RE.fullmatch(symbol):
            return False
        if cfg.exclude_leveraged_inverse and is_leveraged_or_inverse_etf(symbol, name):
            return False
        return True
    return bool(re.fullmatch(r"[1-9][0-9]{3}", symbol))


def run_premarket_screen(cfg: ScreenerConfig, dump_raw: bool = False) -> List[Candidate]:
    """階段一：盤前初篩（依昨日收盤價、昨日成交量、排除注意／處置股與槓反 ETF）。"""
    rows = fetch_json(TWSE_STOCK_DAY_ALL_URL, timeout=25)
    if dump_raw:
        print(f"[RAW DUMP] TWSE STOCK_DAY_ALL: count={len(rows)}, sample={json.dumps(rows[:2], ensure_ascii=False)}")
    notice_set, punish_set = fetch_restricted_symbols(dump_raw=dump_raw)
    excluded = notice_set | punish_set

    candidates: List[Candidate] = []
    for r in rows:
        symbol = str(r.get("Code") or "").strip()
        name = str(r.get("Name") or "").strip()
        if not symbol or symbol in excluded:
            continue
        if not is_eligible_ticker(symbol, cfg, name=name):
            continue

        prev_close = safe_float(r.get("ClosingPrice"))
        vol_shares = safe_int(r.get("TradeVolume"))
        vol_lots = vol_shares // 1000

        if not _price_in_range(prev_close, cfg):
            continue
        if vol_lots < cfg.min_prev_volume_lots:
            continue

        candidates.append(
            Candidate(
                symbol=symbol,
                name=name,
                prev_close=prev_close,
                prev_volume_lots=vol_lots,
                score=float(vol_lots),
            )
        )

    candidates.sort(key=lambda c: c.prev_volume_lots, reverse=True)
    return candidates


def fetch_fubon_tse_snapshot(dump_raw: bool = False, rest_stock: object = None) -> Dict[str, dict]:
    """透過富邦新一代 API 取得上市全市場即時快照（僅查詢行情，不下單）。可複用既有 rest_stock 避免重複登入。"""
    def _query(client: object) -> Dict[str, dict]:
        snap = client.snapshot.quotes(market="TSE")  # type: ignore[attr-defined]
        items = snap.get("data", []) if isinstance(snap, dict) else []
        snap_map = {str(item.get("symbol", "")).strip(): item for item in items if item.get("symbol")}
        if dump_raw:
            sample_keys = [k for k in ("3481", "2409", "2892", "00631L") if k in snap_map]
            samples = {k: snap_map[k] for k in sample_keys}
            print(f"[RAW DUMP] Fubon snapshot TSE: count={len(snap_map)}, has_00631L={'00631L' in snap_map}")
            print(json.dumps(samples or (items[:2] if items else []), ensure_ascii=False, indent=2, default=str))
        return snap_map

    if rest_stock is not None:
        return _query(rest_stock)

    from fubon_neo.sdk import FubonSDK

    fubon_id = os.getenv("FUBON_ID", "").strip()
    fubon_pw = os.getenv("FUBON_PASSWORD", "").strip()
    cert_path = os.getenv("FUBON_CERT_PATH", "").strip()
    cert_pw = os.getenv("FUBON_CERT_PASSWORD", "").strip()
    if not all([fubon_id, fubon_pw, cert_path, cert_pw]):
        raise RuntimeError("早盤模式需於 .env 設定 FUBON_ID / FUBON_PASSWORD / FUBON_CERT_PATH / FUBON_CERT_PASSWORD")

    if not Path(cert_path).exists():
        raise FileNotFoundError(f"找不到富邦憑證檔案：{cert_path}")

    sdk = None
    for attempt in range(3):
        try:
            sdk = FubonSDK()
            break
        except Exception as exc:
            if "IO error" in str(exc) and attempt < 2:
                print(f"[富邦連線] 初始化瞬斷（{exc}），2 秒後重試（第 {attempt + 1}/2 次）...")
                time.sleep(2.0)
                continue
            raise
    assert sdk is not None
    login_res = sdk.login(fubon_id, fubon_pw, cert_path, cert_pw)
    if not getattr(login_res, "is_success", False):
        raise RuntimeError(f"富邦 API 登入失敗：{login_res}")

    try:
        for attempt in range(3):
            try:
                sdk.init_realtime()
                break
            except Exception as exc:
                err_s = str(exc)
                if ("Dns Failed" in err_s or "IO error" in err_s or "11001" in err_s) and attempt < 2:
                    print(f"[富邦連線] 行情授權初始化瞬斷（{exc}），2 秒後重試（第 {attempt + 1}/2 次）...")
                    time.sleep(2.0)
                    continue
                raise
        return _query(sdk.marketdata.rest_client.stock)
    finally:
        try:
            sdk.logout()
        except Exception:
            pass
        try:
            if hasattr(sdk, "shutdown"):
                sdk.shutdown()
        except Exception:
            pass


def run_intraday_screen(
    premarket_pool: List[Candidate],
    cfg: ScreenerConfig,
    dump_raw: bool = False,
    rest_stock: object = None,
    rvol_baseline: Optional[Dict[str, Dict[str, float]]] = None,
    volatility_map: Optional[Dict[str, float]] = None,
) -> List[Candidate]:
    """階段二：早盤即時複篩（套用 20 日均振幅高波動濾網、跳空上限、守平盤、早盤量能與振幅排序；自動附加 RVOL 參考標籤）。"""
    from rvol_cache import (
        build_or_update_volatility_cache,
        calc_rvol,
        load_rvol_cache,
        load_volatility_cache,
    )

    snapshot_map = fetch_fubon_tse_snapshot(dump_raw=dump_raw, rest_stock=rest_stock)
    now_dt = datetime.now(TZ_TAIPEI)
    today_str = now_dt.strftime("%Y-%m-%d")
    now_hhmm = now_dt.strftime("%H:%M")
    baseline_map = rvol_baseline if rvol_baseline is not None else load_rvol_cache(today_str)
    if volatility_map is not None:
        vol_range_map = volatility_map
    else:
        vol_range_map = load_volatility_cache(today_str)
        if cfg.min_avg_range_20d_pct > 0 and rest_stock is not None and hasattr(rest_stock, "historical"):
            vol_range_map = build_or_update_volatility_cache(
                rest_stock,
                [c.symbol for c in premarket_pool],
                date_str=today_str,
            )
    qualified: List[Candidate] = []

    for c in premarket_pool:
        avg_r20 = vol_range_map.get(c.symbol)
        if cfg.min_avg_range_20d_pct > 0 and avg_r20 is not None and avg_r20 < cfg.min_avg_range_20d_pct:
            continue

        q = snapshot_map.get(c.symbol)
        if not q:
            continue

        open_p = safe_float(q.get("openPrice"))
        high_p = safe_float(q.get("highPrice"))
        low_p = safe_float(q.get("lowPrice"))
        last_p = safe_float(q.get("lastPrice") or q.get("closePrice"))
        vol_lots = safe_int(q.get("tradeVolume"))

        if last_p <= 0 or open_p <= 0 or c.prev_close <= 0:
            continue
        if not _price_in_range(last_p, cfg):
            continue

        gap_pct = (open_p - c.prev_close) / c.prev_close * 100.0
        chg_pct = (last_p - c.prev_close) / c.prev_close * 100.0
        range_pct = ((high_p - low_p) / c.prev_close * 100.0) if high_p >= low_p else 0.0

        # 套用檢查清單紅線過濾（多空雙向：排除跳空過大、逼近漲跌停、量能不足）
        if not (cfg.min_open_gap_pct < gap_pct < cfg.max_open_gap_pct):
            continue
        if not (cfg.min_intraday_change_pct <= chg_pct < cfg.max_intraday_change_pct):
            continue
        if vol_lots < cfg.min_early_volume_lots:
            continue

        rvol_val = calc_rvol(c.symbol, now_hhmm, float(vol_lots), baseline_map)
        if cfg.min_rvol > 0 and rvol_val is not None and rvol_val < cfg.min_rvol:
            continue

        # 綜合評分（多空雙向）：偏好方向明確、振幅充沛且成交量大的標的
        vol_ratio_vs_prev = vol_lots / max(1, c.prev_volume_lots)
        score = (abs(chg_pct) * 1.2) + (range_pct * 2.0) + (vol_ratio_vs_prev * 20.0)

        c.open_price = open_p
        c.high_price = high_p
        c.low_price = low_p
        c.last_price = last_p
        c.change_pct = round(chg_pct, 2)
        c.gap_pct = round(gap_pct, 2)
        c.range_pct = round(range_pct, 2)
        c.intraday_volume_lots = vol_lots
        c.rvol = rvol_val
        c.avg_range_20d_pct = avg_r20
        c.score = round(score, 2)
        qualified.append(c)

    qualified.sort(key=lambda x: x.score, reverse=True)
    return qualified


def format_report(candidates: List[Candidate], mode: str, top_n: int) -> str:
    now_str = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M")
    title = "盤前初篩名單（依昨日成交量排序）" if mode == "premarket" else "早盤即時複篩名單（09:20 實戰觀察）"
    lines = [f"📋 台股當沖選股結果｜{title}", f"時間：{now_str}", ""]

    shown = candidates[:top_n]
    if not shown:
        lines.append("目前沒有完全符合所有風控條件的標的，建議觀望或放寬早盤量能門檻。")
        return "\n".join(lines)

    for idx, c in enumerate(shown, 1):
        if mode == "premarket":
            lines.append(
                f"{idx}. {c.name}（{c.symbol}）｜昨收 {c.prev_close:.2f}｜昨量 {c.prev_volume_lots:,} 張"
            )
        else:
            rvol_suffix = ""
            if c.rvol is not None:
                fire = "🔥" if c.rvol >= 2.5 else ("⚡" if c.rvol >= 1.5 else "")
                rvol_suffix = f"｜{fire}RVOL {c.rvol:.2f}x"
            vol20_suffix = f"｜20日均振 {c.avg_range_20d_pct:.1f}%" if c.avg_range_20d_pct is not None else ""
            bias_tag = "偏多" if (c.change_pct or 0.0) > 0.2 else ("偏空" if (c.change_pct or 0.0) < -0.2 else "平盤")
            lines.append(
                f"{idx}. {c.name}（{c.symbol}）[{bias_tag}]｜現價 {c.last_price:.2f}（{c.change_pct:+.2f}%）\n"
                f"   開/高/低：{c.open_price:.2f}/{c.high_price:.2f}/{c.low_price:.2f}（振幅 {c.range_pct:.2f}%）｜"
                f"今量 {c.intraday_volume_lots:,} 張{vol20_suffix}{rvol_suffix}"
            )

    symbols_csv = ",".join(c.symbol for c in shown)
    lines.append("")
    lines.append(f"可直接貼入監控腳本：WATCHLIST={symbols_csv}")
    return "\n".join(lines)


def send_line_message(text: str) -> None:
    flag = os.getenv("ENABLE_LINE_NOTIFY", "true").strip().lower()
    if flag in ("0", "false", "no", "off"):
        print("[提示] 已於 .env 設定 ENABLE_LINE_NOTIFY=false，略過 LINE 推播。")
        return
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    user_id = os.getenv("LINE_USER_ID", "").strip()
    if not token or not user_id:
        print("[警告] 未設定 LINE_CHANNEL_ACCESS_TOKEN 或 LINE_USER_ID，略過 LINE 推播。")
        return
    resp = requests.post(
        LINE_PUSH_ENDPOINT,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json={"to": user_id, "messages": [{"type": "text", "text": text[:4900]}]},
        timeout=10,
    )
    if resp.status_code == 200:
        print("已成功推播選股名單至 LINE。")
    else:
        print(f"[LINE 推播失敗] HTTP {resp.status_code}: {resp.text}")


def save_watchlist_file(
    symbols: List[str],
    mode: str,
    path: Path = DEFAULT_WATCHLIST_PATH,
    now_dt: Optional[datetime] = None,
) -> Path:
    """將選股結果寫入 watchlist.txt（含日期標頭，供 fubon_vwap_monitor.py 檢查是否為今日新鮮名單）。"""
    dt = now_dt or datetime.now(TZ_TAIPEI)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# date={dt.strftime('%Y-%m-%d')} mode={mode} generated_at={dt.strftime('%H:%M:%S')} count={len(symbols)}"
    symbols_csv = ",".join(symbols)
    path.write_text(f"{header}\n{symbols_csv}\n", encoding="utf-8")
    return path


def load_watchlist_file(
    path: Path = DEFAULT_WATCHLIST_PATH,
    expected_date: Optional[str] = None,
) -> Tuple[Optional[List[str]], str]:
    """
    讀取 watchlist.txt。
    回傳：(標的清單或 None（若不存在／過期）, 狀態說明)。
    注意：若今日明確篩出 0 檔，會回傳 ([], "...") 以區別「無檔案／過期 (None)」。
    """
    if not path.exists():
        return None, f"找不到清單檔案：{path}"

    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    file_date: Optional[str] = None
    symbols: List[str] = []

    for ln in lines:
        if ln.startswith("#"):
            m = re.search(r"date=(\d{4}-\d{2}-\d{2})", ln)
            if m:
                file_date = m.group(1)
            continue
        for token in ln.split(","):
            sym = token.strip()
            if sym:
                symbols.append(sym)

    if expected_date and file_date and file_date != expected_date:
        return None, f"清單檔案日期為 {file_date}（非今日 {expected_date}，已略過過期名單）"

    return symbols, f"已載入 {path.name}（日期 {file_date or '未標記'}，共 {len(symbols)} 檔）"


def main() -> int:
    parser = argparse.ArgumentParser(description="台股當沖自動選股工具（證交所 OpenAPI + 富邦 Neo API）")
    parser.add_argument("--mode", choices=["premarket", "intraday"], default="premarket", help="premarket=盤前初篩 / intraday=早盤即時複篩")
    parser.add_argument("--top", type=int, default=5, help="顯示前幾檔候選（預設 5）")
    parser.add_argument("--stocks-only", action="store_true", help="改回篩選上市一般個股（預設只限 ETF）")
    parser.add_argument("--allow-leveraged-etf", action="store_true", help="ETF 模式下允許槓桿／反向型 ETF（正2/反1，預設排除）")
    parser.add_argument("--min-price", type=float, default=0.0, help="最低股價（預設 0=不限制）")
    parser.add_argument("--max-price", type=float, default=0.0, help="最高股價（預設 0=不限制）")
    parser.add_argument("--min-early-vol", type=int, default=3000, help="早盤最低成交量門檻（張，預設 3000）")
    parser.add_argument("--min-avg-range-20d", type=float, default=0.0, help="近 20 日平均日振幅下限 %%（預設 0 關閉，個股模式建議 3.5）")
    parser.add_argument("--long-only", action="store_true", help="僅篩選早盤守平盤以上（>=0%%）偏多標的；預設支援多空雙向（-3%% ~ +6%%）")
    parser.add_argument("--min-rvol", type=float, default=0.0, help="早盤 RVOL 下限（預設 0.0 僅顯示參考不設硬門檻）")
    parser.add_argument("--build-rvol-cache", action="store_true", help="為盤前初篩候選池建立 14 日 RVOL 與 20 日均振幅快取（需富邦 API）")
    parser.add_argument("--include-etf", type=str, default="", help="個股模式下額外允許的 ETF 代號（以逗號分隔，例如 00631L）")
    parser.add_argument("--notify-line", action="store_true", help="將結果推播至 LINE")
    parser.add_argument("--notify-telegram", action="store_true", help="將結果推播至 Telegram")
    parser.add_argument("--notify-windows", action="store_true", help="同時發送 Windows 電腦桌面通知")
    parser.add_argument("--save-watchlist", action="store_true", help="將結果代號寫入 watchlist.txt（含今日日期標頭）")
    parser.add_argument("--watchlist-file", type=str, default=str(DEFAULT_WATCHLIST_PATH), help="自訂 watchlist 輸出路徑")
    parser.add_argument("--dump-raw", action="store_true", help="印出證交所與富邦 API 原始欄位結構供驗證")
    args = parser.parse_args()

    allow_etfs = tuple(s.strip() for s in args.include_etf.split(",") if s.strip())
    cfg = ScreenerConfig(
        etf_only=not args.stocks_only,
        exclude_leveraged_inverse=not args.allow_leveraged_etf,
        min_price=args.min_price,
        max_price=args.max_price if args.max_price > 0 else float("inf"),
        top_n=args.top,
        min_early_volume_lots=args.min_early_vol,
        min_avg_range_20d_pct=args.min_avg_range_20d,
        min_intraday_change_pct=0.0 if args.long_only else -3.0,
        min_rvol=args.min_rvol,
        leveraged_etf_allowlist=allow_etfs,
    )
    premarket_pool = run_premarket_screen(cfg, dump_raw=args.dump_raw)
    print(f"盤前初篩共找到 {len(premarket_pool)} 檔符合「{describe_screener_scope(cfg)}」之標的。")

    if (args.build_rvol_cache or args.mode == "intraday") and premarket_pool:
        from fubon_neo.sdk import FubonSDK
        from rvol_cache import build_or_update_rvol_cache, build_or_update_volatility_cache

        fubon_id = os.getenv("FUBON_ID", "").strip()
        fubon_pw = os.getenv("FUBON_PASSWORD", "").strip()
        cert_path = os.getenv("FUBON_CERT_PATH", "").strip()
        cert_pw = os.getenv("FUBON_CERT_PASSWORD", "").strip()
        if not all([fubon_id, fubon_pw, cert_path, cert_pw]):
            raise RuntimeError("需於 .env 設定 FUBON_ID / FUBON_PASSWORD / FUBON_CERT_PATH / FUBON_CERT_PASSWORD")
        if not Path(cert_path).exists():
            raise FileNotFoundError(f"找不到富邦憑證檔案：{cert_path}")

        sdk = FubonSDK()
        res = sdk.login(fubon_id, fubon_pw, cert_path, cert_pw)
        if not getattr(res, "is_success", False):
            raise RuntimeError(f"富邦 API 登入失敗：{res}")
        try:
            sdk.init_realtime()
            rest_stock = sdk.marketdata.rest_client.stock
            pool_syms = [c.symbol for c in premarket_pool]
            rvol_map = None
            vol_map = None
            if args.build_rvol_cache:
                rvol_map = build_or_update_rvol_cache(rest_stock, pool_syms)
                print(f"已完成 {len(rvol_map)} 檔標的 14 日 RVOL 基準快取。")
            if args.build_rvol_cache or cfg.min_avg_range_20d_pct > 0:
                vol_map = build_or_update_volatility_cache(rest_stock, pool_syms)
                print(f"已完成 {len(vol_map)} 檔標的 20 日平均日振幅快取（門檻 >= {cfg.min_avg_range_20d_pct:.1f}%）。")
            if args.mode == "intraday":
                final_list = run_intraday_screen(
                    premarket_pool,
                    cfg,
                    dump_raw=args.dump_raw,
                    rest_stock=rest_stock,
                    rvol_baseline=rvol_map,
                    volatility_map=vol_map,
                )
            else:
                final_list = premarket_pool
        finally:
            try:
                sdk.logout()
            except Exception:
                pass
            try:
                if hasattr(sdk, "shutdown"):
                    sdk.shutdown()
            except Exception:
                pass
    else:
        final_list = premarket_pool if args.mode == "premarket" else []
    report = format_report(final_list, args.mode, cfg.top_n)
    print("\n" + report + "\n")

    if args.save_watchlist:
        selected_symbols = [c.symbol for c in final_list[: cfg.top_n]]
        saved_path = save_watchlist_file(selected_symbols, mode=args.mode, path=Path(args.watchlist_file))
        print(f"已寫入 {saved_path}：{','.join(selected_symbols) or '（無符合標的）'}")

    if args.notify_line:
        send_line_message(report)

    if args.notify_telegram:
        from telegram_notify import send_telegram_message

        if send_telegram_message(report):
            print("已成功推播選股名單至 Telegram。")
        else:
            print("[警告] Telegram 推播未發送（請確認 .env 已設定 TELEGRAM_BOT_TOKEN 與 TELEGRAM_CHAT_ID）。")

    if args.notify_windows or args.notify_line or args.notify_telegram:
        from windows_notify import send_windows_notification

        selected_symbols = [c.symbol for c in final_list[: cfg.top_n]]
        mode_zh = "盤前初篩" if args.mode == "premarket" else "早盤即時複篩"
        body = (
            f"符合標的（{len(selected_symbols)} 檔）：{', '.join(selected_symbols)}"
            if selected_symbols
            else "目前無符合風控條件標的，建議觀望。"
        )
        send_windows_notification(f"台股當沖選股｜{mode_zh}", body)

    return 0


if __name__ == "__main__":
    sys.exit(main())
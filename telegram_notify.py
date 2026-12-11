#!/usr/bin/env python3
"""
Telegram Bot API 推播模組 (telegram_notify.py)
==========================================================================
用途：
  - 透過 Telegram Bot API (`sendMessage`) 將早盤選股、盤中訊號與收盤摘要推播至指定聊天室／群組
  - 支援以逗號分隔的多個 TELEGRAM_CHAT_ID
  - 內建暫時性錯誤（HTTP 429 / 5xx / 網路瞬斷）退避重試與 Token 遮罩保護，絕不將 Bot Token 寫入日誌
  - 若 .env 未設定 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID，或 ENABLE_TELEGRAM_NOTIFY=false，將安靜略過
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, List, Optional

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests

TELEGRAM_API_BASE = "https://api.telegram.org"


def _is_placeholder(val: str) -> bool:
    v = val.strip()
    if not v:
        return True
    lower = v.lower()
    return v.startswith("你的") or "xxxx" in lower or "your_" in lower


def parse_chat_ids(raw: str) -> List[str]:
    """解析單一或逗號分隔的多個 Telegram Chat ID。"""
    ids: List[str] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned and not _is_placeholder(cleaned):
            ids.append(cleaned)
    return ids


def is_telegram_notify_enabled(
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> bool:
    """檢查 Telegram 推播開關與憑證是否有效啟用。"""
    flag = os.getenv("ENABLE_TELEGRAM_NOTIFY", "true").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    raw_ids = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")
    if _is_placeholder(token):
        return False
    return len(parse_chat_ids(raw_ids)) > 0


def _mask_token(msg: str, token: str) -> str:
    if token and token in msg:
        return msg.replace(token, "***BOT_TOKEN***")
    return msg


def send_telegram_message(
    text: str,
    *,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    dry_run: bool = False,
    max_retries: int = 2,
    timeout: int = 10,
    logger: Optional[logging.Logger] = None,
    post_fn: Optional[Callable[..., Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """
    透過 Telegram Bot API 發送純文字推播訊息（免去 Markdown 特殊字元跳脫失敗風險）。
    回傳：至少成功送達一個 chat_id 則回傳 True，否則 False。
    """
    log = logger or logging.getLogger("fubon_vwap_monitor")
    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    raw_ids = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

    if not is_telegram_notify_enabled(token, raw_ids):
        return False

    chat_ids = parse_chat_ids(raw_ids)
    if not chat_ids:
        return False

    if dry_run:
        log.info("[DRY-RUN] 略過實際 Telegram 推播（目標 %d 個聊天室）。", len(chat_ids))
        return False

    http_post = post_fn or requests.post
    endpoint = f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"
    # Telegram 單則純文字上限 4096 字元
    safe_text = text[:4000]
    any_sent = False

    for cid in chat_ids:
        payload = {
            "chat_id": cid,
            "text": safe_text,
            "disable_web_page_preview": True,
        }
        for attempt in range(max_retries + 1):
            try:
                resp = http_post(endpoint, json=payload, timeout=timeout)
                status = getattr(resp, "status_code", 0)
                if status == 200:
                    any_sent = True
                    break

                retryable = status == 429 or (isinstance(status, int) and status >= 500)
                body_preview = _mask_token(str(getattr(resp, "text", ""))[:300], token)
                log.warning(
                    "[Telegram 推播失敗] chat_id=%s HTTP %s: %s（第 %d/%d 次）",
                    cid,
                    status,
                    body_preview,
                    attempt + 1,
                    max_retries + 1,
                )
                if not retryable or attempt >= max_retries:
                    break

                wait_sec = 1.5 * (2 ** attempt)
                try:
                    data = resp.json()
                    retry_after = (data.get("parameters") or {}).get("retry_after")
                    if retry_after is not None:
                        wait_sec = max(1.0, float(retry_after))
                except Exception:
                    pass
                sleep_fn(wait_sec)
            except Exception as exc:
                safe_err = _mask_token(str(exc), token)
                log.warning(
                    "[Telegram 推播連線異常] chat_id=%s %s（第 %d/%d 次）",
                    cid,
                    safe_err,
                    attempt + 1,
                    max_retries + 1,
                )
                if attempt >= max_retries:
                    break
                sleep_fn(1.5 * (2 ** attempt))

    return any_sent

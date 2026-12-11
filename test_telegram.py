#!/usr/bin/env python3
"""
Telegram Bot 推播連線測試與 Chat ID 查詢腳本 (test_telegram.py)
==========================================================================
使用方式：
  python test_telegram.py                # 發送一則測試訊息至 .env 設定的 TELEGRAM_CHAT_ID
  python test_telegram.py --get-chat-id  # 查詢最近傳訊給 Bot 的聊天室 chat_id（方便首次設定）
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import requests
from dotenv import load_dotenv

from telegram_notify import TELEGRAM_API_BASE, _is_placeholder, _mask_token, parse_chat_ids, send_telegram_message

TZ_TAIPEI = ZoneInfo("Asia/Taipei")


def fetch_recent_chat_ids(token: str) -> int:
    """呼叫 Telegram getUpdates 列出近期與此 Bot 互動的聊天室 ID。"""
    url = f"{TELEGRAM_API_BASE}/bot{token}/getUpdates"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            print(f"[失敗] HTTP {resp.status_code}: {_mask_token(resp.text[:300], token)}")
            return 1
        data = resp.json()
        updates = data.get("result", []) if isinstance(data, dict) else []
        if not updates:
            print("[提示] 尚無任何對話紀錄。請先在 Telegram 打開你的 Bot 點擊「開始 /start」或傳送任一訊息，再重新執行一次。")
            return 0

        seen = {}
        for upd in updates:
            msg = upd.get("message") or upd.get("channel_post") or upd.get("edited_message") or {}
            chat = msg.get("chat") or {}
            cid = chat.get("id")
            if cid is not None:
                title = chat.get("title") or " ".join(
                    p for p in (chat.get("first_name"), chat.get("last_name")) if p
                ) or chat.get("username") or "未知"
                seen[str(cid)] = f"{chat.get('type', '?')}｜{title}"

        if not seen:
            print("[提示] 找不到有效 chat_id，請先私訊你的 Bot 任意文字後再重試。")
            return 0

        print("找到以下 Telegram 聊天室，請將對應的 chat_id 填入 .env 的 TELEGRAM_CHAT_ID：")
        for cid, desc in seen.items():
            print(f"  - TELEGRAM_CHAT_ID={cid}   （{desc}）")
        return 0
    except Exception as exc:
        print(f"[連線錯誤] {_mask_token(str(exc), token)}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Telegram Bot 推播連線測試工具")
    parser.add_argument("--get-chat-id", action="store_true", help="查詢最近傳訊給 Bot 的聊天室 chat_id")
    args = parser.parse_args()

    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    raw_chat_ids = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if _is_placeholder(token):
        print("[錯誤] 請先在 .env 設定有效的 TELEGRAM_BOT_TOKEN（向 Telegram @BotFather 申請）")
        return 1

    if args.get_chat_id:
        return fetch_recent_chat_ids(token)

    chat_ids = parse_chat_ids(raw_chat_ids)
    if not chat_ids:
        print("[錯誤] 請先在 .env 設定有效的 TELEGRAM_CHAT_ID。")
        print("提示：可先私訊你的 Bot「/start」，再執行：python test_telegram.py --get-chat-id 自動查出。")
        return 1

    now_str = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S")
    text = (
        f"✅【Telegram 推播連線測試成功】\n"
        f"測試時間：{now_str} (台北時間)\n"
        f"專案：台股當沖 5 分 K + VWAP 監控\n"
        f"狀態：Telegram Bot 通道正常，可同步接收盤中多空訊號通知。"
    )

    ok = send_telegram_message(text, bot_token=token, chat_id=raw_chat_ids)
    if ok:
        print(f"[成功] 已發送測試訊息至 Telegram（{now_str}），請檢查 Telegram 是否收到。")
        return 0
    print("[失敗] Telegram 推播未成功，請確認 TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID 與是否已對 Bot 按下 /start。")
    return 1


if __name__ == "__main__":
    sys.exit(main())

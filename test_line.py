#!/usr/bin/env python3
"""
LINE Messaging API 推播連線測試腳本
用途：在實測富邦行情前，先驗證 .env 內的 LINE_CHANNEL_ACCESS_TOKEN 與 LINE_USER_ID 可正常推播至手機。
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

LINE_PUSH_ENDPOINT = "https://api.line.me/v2/bot/message/push"
TZ_TAIPEI = ZoneInfo("Asia/Taipei")


def main() -> int:
    load_dotenv()

    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    user_id = os.getenv("LINE_USER_ID", "").strip()

    if not token or token.startswith("你的"):
        print("[錯誤] 請先在 .env 設定有效的 LINE_CHANNEL_ACCESS_TOKEN")
        return 1
    if not user_id or not user_id.startswith("U") or "xxxx" in user_id:
        print("[錯誤] 請先在 .env 設定有效的 LINE_USER_ID（應為 U 開頭的 33 碼字串）")
        return 1

    now_str = datetime.now(TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S")
    text = (
        f"✅【LINE 推播連線測試成功】\n"
        f"測試時間：{now_str} (台北時間)\n"
        f"專案：台股當沖 5 分 K + VWAP 監控\n"
        f"狀態：Messaging API 通道正常，可接收盤中訊號通知。"
    )

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "to": user_id,
        "messages": [{"type": "text", "text": text}],
    }

    try:
        resp = requests.post(LINE_PUSH_ENDPOINT, headers=headers, json=payload, timeout=10)
        if resp.status_code == 200:
            print(f"[成功] 已發送測試訊息至 LINE（{now_str}），請檢查手機是否收到。")
            return 0
        print(f"[失敗] HTTP {resp.status_code}: {resp.text}")
        return 1
    except requests.RequestException as exc:
        print(f"[連線錯誤] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

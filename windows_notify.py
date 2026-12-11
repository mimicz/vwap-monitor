#!/usr/bin/env python3
"""
Windows 桌面通知模組 (windows_notify.py)
==========================================================================
用途：
  - 免安裝任何第三方套件，透過 Windows 原生 WinRT Toast Notification API 彈出右下角系統通知
  - 通知會留存於 Windows 右下角「通知中心」，並附帶系統提示音效
  - 若系統不支援 WinRT Toast，自動降級為 System.Windows.Forms 系統匣氣球通知
  - 透過 PowerShell -EncodedCommand + CREATE_NO_WINDOW 執行，絕不閃出黑視窗、無編碼亂碼

獨立測試：
  .venv\\Scripts\\python.exe windows_notify.py
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import sys
from typing import Optional
from xml.sax.saxutils import escape as xml_escape

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 使用 Windows PowerShell 內建 AppUserModelID，免額外註冊捷徑即可在 Windows 10/11 正常顯示 Toast
POWERSHELL_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"


def is_windows_notify_enabled() -> bool:
    """檢查環境變數 ENABLE_WINDOWS_NOTIFY（預設啟用 True）。"""
    raw = os.getenv("ENABLE_WINDOWS_NOTIFY", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def build_toast_xml(title: str, message: str) -> str:
    """組裝已安全轉義之 Windows Toast Notification XML。"""
    safe_title = xml_escape((title or "台股當沖 VWAP 監控").strip()[:80])
    # Toast 內文限制合理長度並保留換行
    safe_body = xml_escape((message or "").strip()[:320])
    return (
        '<toast duration="short">'
        "<visual>"
        '<binding template="ToastGeneric">'
        f"<text>{safe_title}</text>"
        f"<text>{safe_body}</text>"
        "</binding>"
        "</visual>"
        '<audio src="ms-winsoundevent:Notification.Default" />'
        "</toast>"
    )


def build_toast_powershell_script(title: str, message: str) -> str:
    """產出可在 Windows 10/11 執行的原生通知 PowerShell 腳本（含氣球通知降級備援）。"""
    toast_xml = build_toast_xml(title, message)
    # 單引號內僅需將單引號雙寫即可安全傳遞任意字元
    ps_xml = toast_xml.replace("'", "''")
    ps_title = (title or "台股當沖 VWAP 監控").strip()[:80].replace("'", "''")
    ps_body = (message or "").strip()[:240].replace("'", "''").replace("\r\n", "\n").replace("\n", " / ")
    ps_app_id = POWERSHELL_APP_ID.replace("'", "''")

    return f"""
$ErrorActionPreference = 'Stop'
try {{
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
    $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
    $xml.LoadXml('{ps_xml}')
    $toast = New-Object Windows.UI.Notifications.ToastNotification $xml
    $notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{ps_app_id}')
    $notifier.Show($toast)
    Write-Output 'WIN_NOTIFY_MODE=TOAST'
}} catch {{
    try {{
        Add-Type -AssemblyName System.Windows.Forms
        Add-Type -AssemblyName System.Drawing
        $ni = New-Object System.Windows.Forms.NotifyIcon
        $ni.Icon = [System.Drawing.SystemIcons]::Information
        $ni.BalloonTipTitle = '{ps_title}'
        $ni.BalloonTipText = '{ps_body}'
        $ni.Visible = $true
        $ni.ShowBalloonTip(5000)
        Start-Sleep -Seconds 5
        $ni.Dispose()
        Write-Output 'WIN_NOTIFY_MODE=BALLOON'
    }} catch {{
        Write-Error $_
        exit 1
    }}
}}
""".strip()


def send_windows_notification(
    title: str,
    message: str,
    *,
    enabled: bool = True,
    blocking: bool = False,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """
    發送 Windows 電腦桌面通知。
    - blocking=False（盤中預設）：背景非同步觸發，不阻塞主監控迴圈。
    - blocking=True（測試用）：等待 PowerShell 回傳執行結果。
    """
    log = logger or logging.getLogger("fubon_vwap_monitor")

    if not enabled or not is_windows_notify_enabled():
        return False
    if sys.platform != "win32":
        return False

    try:
        ps_script = build_toast_powershell_script(title, message)
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            encoded,
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        if blocking:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=creationflags,
            )
            if res.returncode == 0:
                return True
            log.warning("[Windows 通知失敗] RC=%s %s", res.returncode, res.stderr.strip()[:200])
            return False

        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        return True
    except Exception as exc:
        log.warning("[Windows 通知例外] %s", exc)
        return False


def main() -> int:
    ok = send_windows_notification(
        "台股當沖 VWAP 監控｜桌面通知測試",
        "Windows 系統通知已啟用！盤中觸發 A/B 級起漲、起跌與停損警訊時，電腦右下角也會即時彈出通知。",
        blocking=True,
    )
    if ok:
        print("[成功] 已發送 Windows 桌面通知，請查看電腦螢幕右下角（或通知中心）。")
        return 0
    print("[失敗] Windows 桌面通知發送失敗。")
    return 1


if __name__ == "__main__":
    sys.exit(main())

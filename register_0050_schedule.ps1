# 建立 Windows 工作排程器（Task Scheduler）輔助腳本：0050 > MA60 盤後 Telegram 狀態提醒
# 預設：每週一至週五 16:00 自動執行 run_0050_ma60.bat --scheduled（休市日自動安靜略過）
# 使用方式：
#   powershell -ExecutionPolicy Bypass -File .\register_0050_schedule.ps1
# 移除排程：
#   Unregister-ScheduledTask -TaskName "TW0050MA60Watch" -Confirm:$false

param(
    [string]$TaskName = "TW0050MA60Watch",
    [string]$StartTime = "16:00"
)

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BatPath = Join-Path $ProjectDir "run_0050_ma60.bat"

if (!(Test-Path $BatPath)) {
    Write-Error "找不到 $BatPath，請確認檔案存在。"
    exit 1
}

$Action = New-ScheduledTaskAction `
    -Execute "cmd.exe" `
    -Argument ('/c ""' + $BatPath + '" --scheduled"') `
    -WorkingDirectory $ProjectDir

$Trigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday `
    -At $StartTime

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 15)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "0050 > MA60 盤後 Telegram 狀態提醒（每週一至五 16:00 執行 run_0050_ma60.bat，唯讀 TWSE 公開資料、無下單）" `
    -Force | Out-Null

Write-Host "[完成] 已註冊工作排程 '$TaskName'：每週一至週五 $StartTime 自動執行 run_0050_ma60.bat --scheduled。" -ForegroundColor Green
Write-Host "       執行紀錄將自動寫入 $ProjectDir\logs\0050_ma60.log"
Write-Host "       若要移除排程請執行：Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"

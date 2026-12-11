# 建立 Windows 工作排程器（Task Scheduler）輔助腳本
# 預設：每週一至週五 08:50 自動執行 run_morning_auto.bat（09:15 自動複篩、09:20-13:25 監控、13:26 自動收工）
# 使用方式：
#   powershell -ExecutionPolicy Bypass -File .\register_schedule.ps1
# 移除排程：
#   Unregister-ScheduledTask -TaskName "FubonVWAPMonitor" -Confirm:$false

param(
    [string]$TaskName = "FubonVWAPMonitor",
    [string]$StartTime = "08:50",
    [switch]$FallbackEnv
)

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BatPath = Join-Path $ProjectDir "run_morning_auto.bat"

if (!(Test-Path $BatPath)) {
    Write-Error "找不到 $BatPath，請確認檔案存在。"
    exit 1
}

$BatArgs = "--scheduled"
if ($FallbackEnv) {
    $BatArgs += " --fallback-env"
}

$Action = New-ScheduledTaskAction `
    -Execute "cmd.exe" `
    -Argument ('/c ""' + $BatPath + '" ' + $BatArgs + '"') `
    -WorkingDirectory $ProjectDir

$Trigger = New-ScheduledTaskTrigger `
    -Weekly `
    -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday `
    -At $StartTime

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "台股當沖早盤自動選股與 5 分 K + VWAP 監控推播（每週一至五 08:50 執行 run_morning_auto.bat，僅行情通知無下單）" `
    -Force | Out-Null

Write-Host "[完成] 已註冊工作排程 '$TaskName'：每週一至週五 $StartTime 自動執行 run_morning_auto.bat。" -ForegroundColor Green
Write-Host "       執行紀錄將自動寫入 $ProjectDir\logs\"
Write-Host "       若要移除排程請執行：Unregister-ScheduledTask -TaskName '$TaskName' -Confirm:`$false"

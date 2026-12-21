# 台股當沖 5 分 K + VWAP 監控與回測工具 (`vwap-monitor`)

結合 **富邦新一代 API (`fubon-neo`)** 與 **臺灣證券交易所 OpenAPI** 的台股盤中 5 分 K + VWAP 標準差通道監控、自動選股與歷史回測工具。

> **安全邊界聲明**：本專案**嚴格僅做行情查詢、帳務唯讀查詢（`fetch_fills_fubon.py` 的 `filled_history`）、策略計算與訊號推播**，不包含任何自動下單或委託 API；所有帳號、憑證、推播 Token 與真實成交紀錄皆於 `.gitignore` 排除，絕不寫入程式碼或提交至 Git。

---

## 核心功能

- **多空雙向選股 (`fubon_stock_screener.py`)**
  - 盤前初篩（免金鑰，證交所 OpenAPI）：20–40 元、昨量 ≥ 20,000 張、排除注意股／處置股與原型 ETF。
  - 早盤即時複篩（富邦 Snapshot）：搭配 **近 20 日平均日振幅 ≥ 3.5%** 高波動濾網、開幅 `-3% ~ +3%`、早盤漲跌 `-3% ~ +6%` 與早盤量 ≥ 3,000 張，並附上 14 日滾動 **RVOL** 參考標籤。
- **盤中 5 分 K + VWAP ±1σ / ±2σ 即時監控 (`fubon_vwap_monitor.py`)**
  - 共用核心 [strategy_core.py](strategy_core.py) 確保監控與回測邏輯 100% 一致；可透過 `--exit-profile` 切換至與回測共用的 `exit_rules.py` 出場規則（預設 `legacy`）。
  - **做多訊號（`09:20–12:00`）**：`A級｜出量突破早盤高點`、`B級｜回踩均價線轉強`（含 `<= +1σ` 防追高護欄）。
  - **做空訊號（`09:20–11:00`）**：`反彈不過均價線續殺`（含 `> -2σ` 防追空地板護欄），並自動追蹤「**空單買進回補（停利／停損）**」提醒。
  - **真實成本追蹤 (`positions.txt`) 與觀察清單 (`watchlist.txt`) 盤中熱重載**：盤中編輯存檔即於下一次 5 分鐘巡檢生效，免重開程式。
  - **多通道即時推播**：支援 **Telegram Bot API**、**LINE Messaging API**、**Windows 原生桌面通知**（皆可透過 `.env` 的 `ENABLE_TELEGRAM_NOTIFY`／`ENABLE_LINE_NOTIFY`／`ENABLE_WINDOWS_NOTIFY` 或啟動參數 `--no-telegram`／`--no-line`／`--no-win-notify` 獨立開關），並自動寫入每日 `logs/signals_YYYYMMDD.csv` 供複盤。
- **回測引擎 v2 與出場規則研究 (`backtest_v2.py`、`exit_study.py`)**
  - 以真實條件評估策略：下一根開盤成交＋滑價、限價停利需穿價 1 檔、台股實際手續費折數與當沖稅、樣本內／樣本外切分、每日損益 t 值與隨機進場對照組（詳見 [README_backtest_v2.md](README_backtest_v2.md) 與 [README_exit_rules.md](README_exit_rules.md)）。
  - 舊版 `fubon_vwap_backtester.py` 以訊號 K 收盤成交且無滑價（結果偏樂觀），建議改用 `backtest_v2.py`。
- **實盤對帳與策略研究**
  - 唯讀下載自身成交紀錄（`fetch_fills_fubon.py`），並配對當沖回合、扣除稅費、檢查紀律與對照推播延遲／滑價（`reconcile_fills.py`）。
  - 實證研究腳本：盤中 vs 隔夜報酬拆解（`overnight_study.py`）、開盤跳空策略（`gap_study.py`）、虧損加碼回測（`scaling_study.py`）。

---

## 快速開始

### 1. 建立虛擬環境並安裝相依套件
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 建立本機設定檔 `.env`
複製 `.env.example` 為 `.env`，填入富邦 API 帳號／憑證路徑與 LINE 或 Telegram 推播金鑰：
```powershell
Copy-Item .env.example .env
```

### 3. 測試推播連線
```powershell
# 測試 LINE 推播
.venv\Scripts\python.exe test_line.py

# 查詢 Telegram Chat ID 與測試推播
.venv\Scripts\python.exe test_telegram.py --get-chat-id
.venv\Scripts\python.exe test_telegram.py

# 測試 Windows 桌面通知
.venv\Scripts\python.exe fubon_vwap_monitor.py --test-notify
```

### 4. 常用執行指令
```powershell
# 09:15 自動早盤複篩並接續盤中監控（或直接雙擊 run_morning_auto.bat）
.venv\Scripts\python.exe fubon_vwap_monitor.py --auto-screen

# 依 watchlist.txt 啟動盤中監控（或直接雙擊 run_monitor.bat）
.venv\Scripts\python.exe fubon_vwap_monitor.py --watchlist-file watchlist.txt

# 盤中追蹤真實成交部位（複製 positions.txt.example 為 positions.txt，格式：代號,LONG/SHORT,成交均價,張數[,進場時間,初始停損價]）

# 下載歷史 5 分 K 資料（請於收盤 13:35 後、監控結束再執行）
.venv\Scripts\python.exe fetch_data_fubon.py --make-pool pool.txt --pool-min-price 10 --pool-max-price 100 --pool-min-volume 5000
.venv\Scripts\python.exe fetch_data_fubon.py --symbols-file pool.txt --start 2023-05-23

# 回測 v2（手續費 3 折、滑價 1.5 檔；--synthetic 為隨機漫步自我檢查）
.venv\Scripts\python.exe backtest_v2.py --data-dir data\5m --commission-discount 0.3 --slippage-ticks 1.5 --compare-original --orb-top-n 3 --export out
.venv\Scripts\python.exe exit_study.py --data-dir data\5m --commission-discount 0.3 --slippage-ticks 1.5 --side long

# 實盤成交紀錄唯讀下載與對帳（收盤後執行）
.venv\Scripts\python.exe fetch_fills_fubon.py
.venv\Scripts\python.exe reconcile_fills.py --commission-discount 0.3 --since 2026-11-01

# 策略研究腳本
.venv\Scripts\python.exe overnight_study.py --commission-discount 0.3 --export out\overnight
.venv\Scripts\python.exe gap_study.py --commission-discount 0.3
.venv\Scripts\python.exe scaling_study.py --commission-discount 0.3 --slippage-ticks 1.5

# 執行完整單元測試（117 項）
.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -q
```

### 5. 設定 Windows 每日開盤排程（選用）
```powershell
powershell -ExecutionPolicy Bypass -File .\register_schedule.ps1
```
排程將於每週一至週五 `08:50` 自動執行 `run_morning_auto.bat --scheduled`（內建台灣國定休市日跳過機制）。

---

## 專案結構

| 檔案 | 說明 |
| :--- | :--- |
| `strategy_core.py` | 共用策略核心（VWAP、±1σ / ±2σ 通道、多空訊號與出場規則） |
| `rvol_cache.py` | 14 日 RVOL 基準快取與 20 日平均日振幅快取模組 |
| `fubon_stock_screener.py` | 證交所盤前初篩 ＋ 富邦早盤多空即時複篩 |
| `fubon_vwap_monitor.py` | 盤中 5 分 K 監控、熱重載、多通道推播（含 `--exit-profile`）與複盤 CSV 記錄 |
| `fubon_vwap_backtester.py` | 舊版歷史 5 分 K 回測工具（僅供參考，建議改用 `backtest_v2.py`） |
| `backtest_v2.py` / `bt2_engine.py` / `bt2_strategies.py` | 回測引擎 v2（下一根開盤＋滑價、穿價停利、樣本內／外、隨機對照） |
| `exit_rules.py` / `bt2_exit_strategies.py` / `exit_study.py` / `monitor_exit_bridge.py` | 共用出場規則研究與監控橋接模組 |
| `tw_market.py` / `fetch_data_fubon.py` / `make_synthetic_data.py` | 台股檔位與成本模型、歷史 5 分 K 下載器、隨機漫步假資料產生器 |
| `fetch_fills_fubon.py` / `reconcile_fills.py` | 唯讀下載自身成交紀錄與當沖回合對帳工具 |
| `overnight_study.py` / `gap_strategies.py` / `gap_study.py` / `scaling_study.py` | 隔夜 vs 盤中報酬、跳空策略與虧損加碼實證研究腳本 |
| `telegram_notify.py` / `windows_notify.py` | Telegram Bot API 與 Windows 原生桌面通知模組 |
| `run_morning_auto.bat` / `run_monitor.bat` | Windows 一鍵啟動批次檔 |
| `register_schedule.ps1` | Windows 工作排程器註冊腳本 |
| `handoff_v3_backtest_research.md` | v3 完整交接文件與研究結論摘要 |
| `README_backtest_v2.md` / `README_exit_rules.md` | 回測 v2 與出場規則詳細使用說明 |
| `test_*.py` | 單元測試（117 項）與推播連線測試工具 |

---

## 免責聲明
本工具僅供個人行情監控與歷史策略研究參考，不構成任何投資建議；實際交易仍須留意券商當沖資格、平盤下放空限制、滑價與手續費成本，投資風險請自行評估。

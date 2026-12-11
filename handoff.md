# 專案交接文件：富邦新一代 API 台股當沖 5 分 K＋VWAP 訊號監控與 LINE 推播

> 本文件設計供使用者下載至本機後，直接交給 **Antigravity** 接續環境建置、實盤連線測試與功能迭代。

## 1. 專案目標與安全邊界

- **核心目標**：在台股盤中（09:20–13:25，台灣時間）每 5 分鐘於 K 棒收定後自動抓取指定標的的即時報價與 5 分 K 資料，計算真實成交量加權均價（VWAP），並依既定規則判斷「起漲點／起跌點」訊號，即時透過 **LINE Messaging API** 推播至個人手機。
- **最高安全邊界（嚴禁違反）**：
  - 本專案**僅做行情查詢與訊號通知，嚴禁串接或執行任何自動下單功能**。
  - 所有帳號、密碼、憑證（`.pfx`）與 LINE Token 僅存於本機 `.env`，**絕不可寫死於程式碼或提交至 Git**。

## 2. 使用者交易策略與風控脈絡

| 項目 | 設定值 | 說明 |
| :--- | :--- | :--- |
| 使用券商 | 富邦證券（`fubon_neo` 新一代 API） | 僅使用 `sdk.marketdata.rest_client.stock` 日內行情 |
| 推播管道 | LINE Messaging API（Push Message） | 端點 `https://api.line.me/v2/bot/message/push` |
| 資金與部位 | 上限 100 萬｜單趟 30～40 萬（練習期 10～15 萬） | 分批順勢進場，嚴禁虧損向下攤平 |
| 單趟目標／停損 | 目標淨利 2,000～3,000 元｜單筆硬停損 3,000～3,500 元 | 單日總虧損 10,000 元熔斷停手 |
| 選股條件 | 股價 20～40 元、昨日成交量 20,000 張以上 | 避開原型 ETF、注意股、處置股；範例標的：`3481`、`2409`、`00631L` |
| 時間紀律 | 09:00–09:20 僅觀察不進場；11:30 時間停損提醒 | 13:25 進入尾盤集合競價後自動停止監控 |

## 3. 訊號邏輯規格與回測依據

程式已依先前對 **2026/12/02 群創（3481）** 的 5 分 K 回測結果（當日跳空開高 +3.19% 至 37.15 後爆量收黑 35.60，早盤 2 次起漲皆為假突破，10:00 破均價線後 3 次起跌訊號全數成立）納入以下規則：

### 過濾器（防開高出貨陷阱）
- **跳空開高出貨過濾**：若開盤價較昨日參考價跳空 `>= +3.0%`，且早盤（前 9 根 5 分 K，約至 09:45）曾有 `>= 2` 根收盤價低於累計 VWAP，自動關閉當日做多起漲提醒，僅保留起跌／停損警訊。

### 起漲訊號（偏多）
1. **回踩均價線轉強**：前一根 5 分 K 回測觸及 VWAP 附近（`low <= vwap * 1.003` 且 `close >= vwap * 0.997`），本根收紅站上 VWAP 且突破前一根高點，量比（對前 3 根均量）`>= 1.2x`。
2. **出量突破早盤高點**：收盤在 VWAP 之上，實體紅 K 突破早盤（前 4 根，09:00–09:20）高點，且量比 `>= 1.5x`。
3. **帶量站回均價線**：前一根收盤在 VWAP 下方，本根實體紅 K 帶量（`>= 1.3x`）由下往上站回 VWAP。

### 起跌／轉弱訊號（停損警訊或空方參考）
1. **帶量跌破均價線**：前一根收盤在 VWAP 之上，本根黑 K 帶量（`>= 1.2x`）灌破 VWAP。
2. **反彈不過均價線續殺**：前一根在 VWAP 下方曾反彈逼近均價線（`high >= vwap * 0.996`），本根收黑跌破前一根低點。
3. **高檔爆量長上影線**：收盤雖仍在 VWAP 上方，但量比 `>= 1.8x` 且上影線長度大於實體 1.5 倍（且大於股價 0.4%）。

## 4. 現有檔案與建議目錄結構

請將本次對話產出的檔案下載後，放置於同一個專案資料夾（例如 `tw-daytrade-monitor/`）：

```text
tw-daytrade-monitor/
├── HANDOFF_富邦當沖訊號監控專案.md        # 本交接文件
├── fubon_vwap_monitor.py                  # 主監控腳本（已完成初版並通過語法檢查）
├── 台股當沖_盤前選股與盤中檢查清單.md        # 人工盤前與盤中操作檢查清單
├── requirements.txt                       # 建議由 Antigravity 建立
├── .env                                   # 本機機密設定（不入版控）
├── .env.example                           # 範本檔
└── .gitignore                             # 忽略 .env、*.pfx、__pycache__、logs/
```

## 5. 上線前環境與金鑰準備清單

### A. Python 環境（Windows 筆電特別注意）
- 建議 Python 3.10+ 並建立獨立虛擬環境（`venv`）。
- 必要套件：
  - `fubon-neo`（富邦新一代 API 官方套件，詳見[富邦 Intraday Quote 文件](https://www.fbs.com.tw/TradeAPI/docs/market-data/http-api/intraday/quote/)與[Intraday Candles 文件](https://www.fbs.com.tw/TradeAPI/docs/market-data/http-api/intraday/candles/)）
  - `requests`
  - `python-dotenv`
  - `tzdata`（**Windows 系統必填**，供標準庫 `zoneinfo.ZoneInfo("Asia/Taipei")` 使用）

### B. 富邦新一代 API 準備
- 確認已完成富邦新一代 API 權限申請，並從富邦系統匯出憑證檔案（`.pfx`）至本機安全路徑。
- 程式目前使用：
  - `sdk.login(FUBON_ID, FUBON_PASSWORD, FUBON_CERT_PATH, FUBON_CERT_PASSWORD)`
  - `sdk.init_realtime()`
  - `sdk.marketdata.rest_client.stock.intraday.quote(symbol=...)`
  - `sdk.marketdata.rest_client.stock.intraday.candles(symbol=..., timeframe="5", sort="asc")`

### C. LINE Messaging API 準備
- 前往 LINE Developers Console 建立 Provider 與 Messaging API Channel，加入該官方帳號為好友。
- 取得 **Channel Access Token（長期）** 與個人 **User ID**（通常以 `U` 開頭的 33 碼字串）。

### D. `.env` 設定範本

```ini
FUBON_ID=你的身分證字號
FUBON_PASSWORD=你的富邦登入密碼
FUBON_CERT_PATH=C:/secure/fubon_cert.pfx
FUBON_CERT_PASSWORD=你的憑證密碼
LINE_CHANNEL_ACCESS_TOKEN=你的_LINE_Channel_Access_Token
LINE_USER_ID=Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
WATCHLIST=3481,2409,00631L
```

## 6. 給 Antigravity 的接續開發任務（建議執行順序）

下載至筆電並以 Antigravity 開啟專案資料夾後，可直接請 Antigravity 依以下階段推進：

### Phase 1：本機環境建置與單次實測（最優先）
1. 建立 `.venv` 虛擬環境、`requirements.txt`（含 `tzdata`）、`.gitignore` 與 `.env.example`。
2. 協助使用者完成 `.env` 設定後，先寫一支小測試確認 LINE Messaging API 推播可正常送達手機。
3. 執行 `python fubon_vwap_monitor.py --once`，印出 `intraday.quote` 與 `intraday.candles` 實際回傳 JSON，驗證欄位名稱（`date`、`open`、`high`、`low`、`close`、`volume`、`average`、`avgPrice`）與富邦最新 SDK 版本（2.2.4+）是否完全一致；若有欄位或時間格式差異即刻修補。

### Phase 2：盤中穩定性與複盤紀錄強化
1. **交易日與例外保護**：加入週末／休市日檢查，以及 API 429 限速重試（Exponential Backoff）與斷線重連機制。
2. **訊號紀錄檔（Log / CSV）**：每次觸發訊號自動寫入 `logs/signals_YYYYMMDD.csv`（含時間、代號、訊號類型、當下價、VWAP、量比），方便盤後對照驗證勝率。
3. **一鍵啟動與排程**：建立 Windows `.bat` 啟動腳本或工作排程器設定，於平日 09:15 自動啟動、13:26 自動結束。

### Phase 3：進階功能（實測穩定後再加）
1. **盤後真實 5 分 K 歷史回測腳本**：串接富邦 `historical.candles`（`timeframe="5"`）回測過去 10～20 個交易日，統計各訊號勝率並微調量比（`1.2x / 1.5x / 1.8x`）與跳空過濾門檻。
2. **盤前自動篩股模組**：開盤前自動篩出符合「股價 20～40 元、昨日量 > 20,000 張、非處置／注意股」的候選清單，推播至 LINE 供當日挑選。

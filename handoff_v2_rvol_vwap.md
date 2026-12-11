# 專案升級交接規格（v2）：導入 RVOL 相對量能＋VWAP 標準差通道

> 本文件供使用者下載後直接交給 **Antigravity（AGY）**，在現有 `fubon_stock_screener.py`、`fubon_vwap_monitor.py` 與 `fubon_vwap_backtester.py` 基礎上進行 v2 策略升級與回測驗證。

## 1. 升級動機與安全紅線

### 為什麼要升級（來自 12/02–12/08 實盤與回測發現）
1. **解決「量能假象」**：只用「昨日成交量 >= 20,000 張」無法區分今天是真有大資金點火還是量縮牛皮；導入 **RVOL（同時段相對量能）** 可精準鎖定今日早盤異常放量的領漲股。
2. **解決「半山腰追高」**：12/04 第一金（2892）回測顯示，若突破訊號觸發時現價已遠離 VWAP（正乖離近 +1.8%），進場容易直接撞上壓力區；導入 **VWAP ± 1σ / ± 2σ 標準差通道**，把買點鎖定在貼近均價線的高風報比區間，並用 +2σ 輔助分批停利。

### 安全邊界（不可更動）
- **僅查詢行情與發送 LINE 推播，嚴禁串接或執行任何自動下單 API**。
- 所有富邦帳密、`.pfx` 憑證與 LINE Token 維持由本機 `.env` 讀取，並保持在 `.gitignore` 中。

## 2. 核心指標數學定義（供 AGY 精準實作）

### 指標 A：RVOL（Relative Volume，同時段相對量能）
- **公式**：
  - `AvgVol_14d(09:00–T)` = 該標的過去 **14 個交易日**中，每日從 `09:00` 累計至時點 `T`（如 `09:15`、`09:20`、`09:30`）的成交量平均值。
  - `RVOL(T) = TodayCumVol(09:00–T) / AvgVol_14d(09:00–T)`
- **API 呼叫與快取策略（防 429 限速）**：
  - 於盤前（`08:45`）透過富邦 `rest_stock.historical.candles(**{'symbol': sym, 'from': start, 'to': end, 'timeframe': '5'})` 一次抓取候選池過去 14 個交易日之 5 分 K，預先計算每個 5 分鐘時間點（`09:05`～`13:25`）的歷史累計均量，存成 `cache/rvol_baseline_YYYYMMDD.json`。
  - 盤中每 5 分鐘巡檢時直接讀本機快取 JSON，**不在盤中重複呼叫歷史 API**。
- **判讀標準**：
  - `RVOL < 1.0`：量能偏弱，禁止觸發突破起漲訊號。
  - `RVOL >= 1.5`：明顯放量達標，允許觸發起漲訊號並優先入選觀察名單。
  - `RVOL >= 2.5`：強勢資金點火，LINE 推播標註 `🔥 高相對量能`。

### 指標 B：VWAP 標準差通道（VWAP ± 1σ / ± 2σ）
對當日截至第 `t` 根 5 分 K 的序列（每根價格 `P_i` 取 `average` 或 `(H + L + C) / 3`，成交量 `V_i`）：
- **累計成交量加權均價**：`VWAP_t = sum(P_i * V_i) / sum(V_i)`
- **累計成交量加權標準差**：`sigma_t = sqrt( sum(V_i * (P_i - VWAP_t)^2) / sum(V_i) )`
- **最小波動保護**：早盤前 4 根（`09:00–09:20`）樣本數少，於 `09:20` 後才啟用通道過濾，並設下限 `sigma_eff = max(sigma_t, VWAP_t * 0.003)`（避免極端收斂時通道過窄）。
- **通道帶定義**：
  - `Upper_1 = VWAP_t + 1.0 * sigma_eff`（**做多起漲買點上限**）
  - `Upper_2 = VWAP_t + 2.0 * sigma_eff`（**短線過熱／分批停利區**）
  - `Lower_1 = VWAP_t - 1.0 * sigma_eff`（**弱勢空方區**）

## 3. 各檔案具體修改規格（File-by-File Tasks）

### A. `fubon_stock_screener.py`（自動選股程式）
1. **盤前模式 (`--mode premarket`)**：
   - 維持原有條件（20～40 元、昨日量 >= 20,000 張、排除證交所注意／處置股與原型 ETF）。
   - 新增 `--build-rvol-cache` 旗標（或預設啟用）：針對初篩通過的候選池，批次抓取近 14 交易日 5 分 K（每檔之間加 `time.sleep(0.2)` 防限速）並寫入 `cache/rvol_baseline_YYYYMMDD.json`。
2. **早盤模式 (`--mode intraday`)**：
   - 載入今日 `rvol_baseline` 快取，依當下時間計算每檔即時 `RVOL`。
   - 新增 `--min-rvol` 參數（預設 `1.5`），過濾掉 `RVOL < min_rvol` 的標的。
   - 更新綜合排序公式：提高 `RVOL` 權重，並在終端輸出與 LINE 推播訊息中顯示每檔的 `RVOL` 倍數。

### B. `fubon_vwap_monitor.py`（盤中 5 分 K 監控與 LINE 推播）
1. **資料結構擴充**：
   - 在 `Candle` dataclass 新增欄位：`sigma`、`upper_1`、`upper_2`、`lower_1`。
   - 在 `parse_candles_with_vwap()` 同步算出每根 K 棒的標準差通道值。
2. **起漲訊號升級（加入反追高護欄＋RVOL 門檻）**：
   - 觸發任何做多起漲訊號（回踩均價線轉強／出量突破早盤高點／帶量站回均價線）時，必須**同時滿足**：
     1. **健康買點帶**：`curr.vwap <= curr.close <= curr.upper_1` 且正乖離 `(curr.close - curr.vwap) / curr.vwap <= 0.012`（超過 +1.2% 不追高，改於 console 印出 `[略過：正乖離過大]`）。
     2. **相對量能確認**：若載入到今日 `rvol_baseline` 快取，要求 `rvol >= 1.5`；若無快取檔則自動退回既有的「前 3 根量比 >= 1.2x」邏輯，維持向後相容。
3. **新增「+2σ 過熱停利提醒」推播**：
   - 當股價收盤觸及或突破 `curr.upper_2`（`curr.close >= curr.upper_2`）時，發送 LINE 通知：
     `🎯【+2σ 過熱帶｜分批停利參考】現價已達均價線上方 2 倍標準差，禁止追多，持有部位可評估分批落袋。`
4. **保留既有紅線**：
   - 維持「開盤跳空 >= +3.0% 且 09:00–09:45 兩度跌破 VWAP → 關閉做多提醒」與「11:30 時間停損提醒」。

### C. `fubon_vwap_backtester.py`（策略回測與 v1/v2 對照）
1. **同步導入通道與 RVOL 邏輯**：與 `fubon_vwap_monitor.py` 共用同一份通道計算與訊號判斷邏輯（建議抽出共用模組 `strategy_core.py`，避免監控與回測邏輯漂移）。
2. **新增 `--compare-v1` 對照模式**：
   - 針對相同標的與日期區間，同時跑 **v1（無通道上限、無 RVOL）** 與 **v2（VWAP～+1σ 買點帶＋+2σ 停利＋RVOL >= 1.5）**，於終端並列輸出：
     - 總交易次數、勝率、平均單筆淨利、最大單筆虧損、累計淨損益（含 0.4% 成本）、獲利因子（Profit Factor）。
3. **選配視覺化**：若本機安裝 `backtesting`（`pip install backtesting`）或 `matplotlib`，可額外輸出單日 5 分 K＋VWAP／±1σ／±2σ＋買賣點標記圖表供複盤。

## 4. 給 AGY 的分階段驗收清單

- [ ] **Step 1（共用核心抽離）**：建立 `strategy_core.py` 統一管理 `Candle`、VWAP ± 1σ/2σ 計算與訊號規則，讓 `monitor` 與 `backtester` 引用同一套邏輯。
- [ ] **Step 2（RVOL 盤前快取實測）**：在 `fubon_stock_screener.py` 實作 14 日 5 分 K 基準抓取與 `cache/rvol_baseline_YYYYMMDD.json` 寫入，實測至少 5 檔標的無限速錯誤。
- [ ] **Step 3（監控腳本單次驗證）**：執行 `python fubon_vwap_monitor.py --once`，確認 console 正確印出 `VWAP`、`+1σ`、`+2σ`、`RVOL` 與 LINE 推播排版無誤。
- [ ] **Step 4（v1 vs. v2 歷史對照回測）**：用富邦 API 抓取近期 10～15 個交易日的真實 5 分 K（建議測 `2892`、`3481`、`2890`、`3704`），執行 `--compare-v1` 驗證 v2 是否有效減少追高停損並提升淨損益。
- [ ] **Step 5（補齊單元測試）**：針對 `compute_vwap_bands()`（含極小標準差邊界、零成交量保護）與 `RVOL` 計算撰寫基本 pytest 測試確保數值正確。

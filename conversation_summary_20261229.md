# 對話摘要：`vwap-monitor` 開發與策略研究進度

> **整理日期**：2026-12-29  
> **專案路徑**：`d:\claude_code_projects\vwap-monitor`  
> **GitHub Repo**：`https://github.com/mimicz/vwap-monitor`（Public，分支 `main`）  
> **目前 HEAD**：`825141f`（已同步 `origin/main`）  
> **協作角色**：依 `handoff_v3_backtest_research.md` 接續 Claude Code，目前由 Antigravity 擔任主要開發者。

---

## 1. 三條紅線（不可違反）

1. **嚴禁任何自動下單**：全專案僅做行情查詢、唯讀帳務查詢（`fetch_fills_fubon.py` 使用 `filled_history`，保留 `test_fetch_fills.py` 唯讀守門測試）、計算與推播，不得呼叫下單／改單／刪單 API。
2. **機密僅存於 `.env`**：帳密、憑證、LINE／Telegram Token 均受 `.gitignore` 保護，不寫入程式碼、文件、日誌或對話輸出。
3. **真實成交紀錄與行情資料不進版控**：`logs/fills_fubon.csv`、`logs/trips_fubon.csv`、`logs/realized_fubon_*.csv`、`data/`、`logs/` 皆維持 gitignore 狀態。

---

## 2. 對話演進脈絡

1. **環境與監控初版**：修正憑證密碼格式問題、串接 `fubon_stock_screener.py` 盤前/早盤複篩至 `fubon_vwap_monitor.py`、處理 `.bat` 執行與視窗閃退問題、新增資安考量說明。
2. **訊號品質與排程通知**：釐清重複發訊原因（同根 5 分 K 多規則觸發）、優化訊號分級（如「A 級起漲」）、加入 Windows 桌面通知與工作日排程（原設 `FubonVWAPMonitor` 08:50 → 後為 08:58）。
3. **v2 策略升級（RVOL + VWAP 通道 + 雙向）**：導入 `handoff_v2_rvol_vwap.md` 規格，放寬進場時段（11:00 → 12:00）、支援做空與回補／停損停利參考訊號、新增 `watchlist.txt` 熱載入概念與 `-2σ` 過冷帶提醒。
4. **推播管道調整**：串接 Telegram Bot（`radar` / `@mimiczRadarBot`），停用 LINE 推播與 Windows 通知，目前僅保留 Telegram 推播。
5. **與 Claude Code 協作交接（v3）**：閱讀 `handoff_v3_backtest_research.md`，完成版控整理並推進各項實證研究與新模組開發。
6. **進階研究與實務調整**：
   - 比較近半年各策略期望值，加入 `0050 > MA60` 盤後每日 Telegram 提醒與排程。
   - 建立尾盤集合競價（`13:20 → 13:30`）波動與方向統計模型，並整合為 `13:23:30` 執行時機建議器。
   - 將選股預設改為「只限 ETF、不限股價」，並補抓多檔高流動性 ETF 歷史資料進行回測。
   - 針對「排除警戒訊號、僅以停利／停損／尾盤平倉出場」進行實測，並補充盤後交易機制選項。

---

## 3. 已提交並推送至 `origin/main` 的核心變更（`4d2814c → 825141f`）

| Commit | 主旨與主要內容 |
| :--- | :--- |
| `b83305d` | **Goal metrics、`preopen_entry` 轉發與波段/當沖研究**：<br>• `bt2_engine.py` 新增 `avg_trades_per_day`、`win_day_rate`、`n_months`、`win_month_rate` 及因果版 `apply_daily_loss_cap()`（預設單日虧損上限 `10,000` 元）。<br>• `backtest_v2.py` 新增 `--daily-loss-cap` 參數與指標輸出；`bt2_exit_strategies.py` 補上 `preopen_entry()` 轉發。<br>• 新增 `intraday_candidates_study.py`（驗證 B-A / B-B / B-C 當沖候選）、`swing_study.py` 與 `test_swing_study.py`（多日波段／隔夜框架，含除權息、分割保護、0.30% 非當沖證交稅、ETF 0.10% 稅率、動態部位比例、排除收盤漲停無法買入）。 |
| `9172ae7` | **盤後 `0050 > MA60` 每日 Telegram 狀態提醒與排程**：<br>• `ma60_watch_0050.py` 免富邦登入，直接抓 TWSE 公開 `STOCK_DAY` 計算還原 MA60，偵測多空轉換與連續天數（狀態存於 `data/0050_ma60_state.json`），避開假日與重複推播。<br>• 新增 `run_0050_ma60.bat`、`register_0050_schedule.ps1`、`test_ma60_watch_0050.py`，註冊 Windows 排程 `TW0050MA60Watch`（週一至週五 `16:00`）。<br>• 實測 `--force` 推播成功（2026-12-22 收盤 `90.45`、MA60 `100.49`、`-9.99%`、空頭第 38 天）。 |
| `548bdd3` | **尾盤集合競價 `±1%` 統計研究**：<br>• `closing_auction_study.py` 與 `test_closing_auction_study.py`：純 Python 實作 L2 邏輯迴歸（IRLS）、ROC-AUC、PR-AUC、Brier Score，使用 19 個因果特徵（`<= 13:20`）預測 `13:20 → 13:30` 波動。 |
| `825141f` | **選股預設改為純 ETF ＆ 新增 `13:23` 尾盤建議器（目前 HEAD）**：<br>• `fubon_stock_screener.py`：`ScreenerConfig` 預設改為 `etf_only=True`、`min_price=0.0`、`max_price=inf`、`min_avg_range_20d_pct=0.0`；新增 `describe_screener_scope()`、`--stocks-only`、`--min-price`、`--max-price`。<br>• 新增 `closing_auction_pooled.py`（103 檔合併、依日期切分樣本）與 `closing_auction_advisor.py`（含 `models/closing_auction_model.json`，極端尾部波動機率上限設為 `0.10`）。<br>• `fubon_vwap_monitor.py` 整合 `13:23:30` 執行 `run_auction_advisor_once()`（新增 `--no-auction-advisor`），更新 `--screen-min-range` 預設值為 `0.0`。<br>• 同步更新並通過 `test_closing_auction_pooled.py`、`test_closing_auction_advisor.py`、`test_screener.py`、`test_monitor.py`。 |

---

## 4. 本機環境、資料與排程現況

- **推播通道有效設定（`.env`，不含機密）**：
  - `LINE`：`False`
  - `Telegram`：`True`
  - `Windows`：`False`（依指示新增 `ENABLE_WINDOWS_NOTIFY=false`）
- **本機 5 分 K 資料（`data/5m/`，共 118 檔，gitignored）**：
  - 103 檔個股（含新增 `2344.csv` 華邦電，46,806 根，`2023-05-23 ~ 2026-12-23`）
  - 15 檔 ETF：`00403A`、`00405A`、`00406A`、`0050`、`0056`、`00631L`、`00632R`、`00664R`、`00685L`、`00919`、`009816`、`00981A`、`009828`、`00991A`、`00992A`
  - 注意：`0050.csv`、`00631L.csv` 截至 `2026-12-18`，其餘 13 檔新抓 ETF 截至 `2026-12-24`。
- **模型檔**：`models/closing_auction_model.json`（以 103 檔個股訓練，**不含 ETF**）。
- **Windows 工作排程**：
  - `TW0050MA60Watch`：啟用中（`Ready`），週一至週五 `16:00` 執行 `run_0050_ma60.bat --scheduled`，日誌寫入 `logs\0050_ma60.log`。
  - `FubonVWAPMonitor`：原排程週一至週五 `08:58`，使用者於 `2026-12-28` 已手動關閉以便抓取 ETF 歷史資料（未獲指示前不要擅自重開）。
- **未追蹤／暫存檔案**：
  - Repo 內未追蹤：`台股當沖實證策略研究 – Tab 1.md`（保留不更動）。
  - 對話 Artifact `scratch/` 內暫存分析腳本：`compare_6m.py`、`backtest_etf_alerts_6m.py`、`test_pure_tpsl_eod.py`。

---

## 5. 核心實證與回測結論

所有回測皆以真實本機資料、手續費 `3折`（最低 20 元）、限價穿價成交（`limit_fill="through"`）與每日群聚 `t_stat_daily` 檢驗：

### 5.1 盤中當沖候選策略（3.5 年、102 檔、滑價 `1.5` tick）
- **24 組組合全數未通過（0/24）**：
  - **B-A**（ORB 做多 + RVOL + `0050` 首根紅 K + 寬停損）：OOS `-0.806% ~ -1.030%`（`t = -3.93 ~ -8.00`）。
  - **B-B**（VWAP 回測限價買、嚴格穿價 1 tick）：OOS `-0.493% ~ -0.574%`（`t = -5.49 ~ -14.81`，逆向選擇效應）。
  - **B-C**（`0050` / `00631L` 尾盤動能）：OOS `-0.344% ~ -0.527%`（`t = -6.33 ~ -22.37`）。

### 5.2 多日波段與隔夜策略（3.5 年、102 檔、非當沖稅 `0.30%`、排除漲停收盤）
- **`0050` 買進持有**（含 `2025-06-18` 一拆四還原）：IS `+71.9%` / OOS `+84.9%` / 全期 **`+218.0%`**（CAGR `38.5%`、Sharpe `1.36`、MDD `-27.5%`、`t=2.56`）。
- **`0050 > MA60`**（含 ETF 交易成本）：IS `+46.1%` / OOS `+86.4%` / 全期 **`+172.4%`**（CAGR `32.6%`、Sharpe **`1.59`**、MDD **`-19.2%`**、`t=3.01`）。
- `0050` 隔夜（含 ETF 成本）：全期 `-39.3%`；102 檔等權持有（未扣成本、含倖存者偏差）：全期 `+75.0%`。
- **13 檔個股選股策略**：IS **12/13 負報酬**，OOS Sharpe 皆未勝過 `0050`。
- **關鍵稽核修正**：原本 `S1b_隔夜_強勢收高` OOS 顯示 `+458.1%`，查核後發現其中 `20.2%`（`658/3251` 筆）為收盤鎖漲停根本買不到的交易；排除後崩跌為 IS `-59.9%`（Sharpe `-3.79`）／OOS `+13.0%`（Sharpe `0.54`）。

### 5.3 近半年橫向比較（`2026-06-18 ~ 2026-12-18`，125 個交易日修正期）
- `0050 > MA120`：`-0.53%`（MDD `-15.37%`）
- `0050 > MA60`：`-10.03%`（MDD `-14.83%`）
- `0050` 買進持有：`-14.58%`（MDD `-27.51%`）
- 7 種波段個股策略：`-14.09% ~ -39.82%`（`S4d` 月動能 `-10.331%`/筆）
- 7 種當沖策略：`-0.464% ~ -1.071%`/筆（`vwap_push` `-968` 元/筆、`t=-7.37`）

### 5.4 尾盤集合競價（`13:20 → 13:30`）統計模型
- **單檔 `2344`（華邦電）**：864 天僅 `14` 天（`1.6%`）波動 `|r| >= 1%`，中位數 `0.20%`；MSCI 調整日達 `14.3%`（非調整日 `1.4%`）。
- **103 檔合併模型**（`87,420` 筆、`IS=737` / `OOS=618` 正樣本）：
  - **波動模型（`|r| >= 1%`）**：OOS **`AUC = 0.786`**（Top 5% 命中率 `8.9%` = `5.05x` lift；`2344` `0.769`、`2337` `0.779`、`2303` `0.760`）。因尾部機率高估（預測 `>20%` 實測約 `9.7%`），已於建議器上限設為 `0.10`。主要驅動因子：`intraday_range`、`hist_auc_vol_10d`、`prev_auc_vol_share`、`is_msci_month_end`（OOS `6.98%` vs `1.58%`）、`late_vol_surge`。
  - **純方向模型**（排除 `29.9%` 平盤）：OOS 準確率 **`60.55%`**（`AUC = 0.621`，基準線 `55.15%`）；門檻 `0.65` 時達 **`65.66%`**（毛利 `+0.137%`）。主要因子：`ret_last_15m`（均值回歸）與 `prev_r_auc`（資金流延續）。
- **獨立交易評估**：即使 `0` 滑價仍大幅虧損（`-324 ~ -354` 元/筆、日 `t = -38.7 ~ -47.1`），僅適合用於**既有掛單的執行時機輔助**（已整合於 `13:23:30` 提醒）。

### 5.5 15 檔 ETF 訊號出場回測（ETF 證交稅 `0.10%`、`3折`）
- **近半年（`266` 筆）**：
  - `slip = 1.5`：勝率 `9.8%`，**`-1,950` 元/筆**（`-1.072%`、`t = -9.03`），**15/15 檔全虧**。
  - `slip = 0.0`：勝率 `36.1%`，**`-469` 元/筆**（`-0.261%`、`t = -3.06`），**15/15 檔全虧**。
  - 相對隨機進場差額 `-156` 元（`t = -0.68`）。低價 ETF 跳動單位陷阱明顯（例：`00664R` 股價 `1.83` 元、1 tick = `0.55%`，平均 `-3,633` 元/筆、勝率 `0.0%`）。
- **全期（`438` 筆）**：`slip = 1.5` → `-1,950` 元/筆（`t = -12.66`）；`slip = 0.0` → `-427` 元/筆（`t = -4.07`）。

### 5.6 純硬性停利／停損／`13:30` 尾盤平倉（排除警戒與 VWAP 出場）
- **36 組組合全數負期望值（36/36）**：
  - 15 檔 ETF：`slip = 1.5` → `-1,481 ~ -1,808` 元/筆；`slip = 0.0` → `-466 ~ -960` 元/筆。
  - 103 檔個股做多 OOS（`6,642` 筆）：`slip = 1.5` → `-955 ~ -1,304` 元/筆；`slip = 0.0` → `-451 ~ -570` 元/筆。
  - 103 檔個股做空 OOS（`9,540` 筆）：`slip = 1.5` → `-656 ~ -1,027` 元/筆；`slip = 0.0` → `-89 ~ -302` 元/筆（受惠日內自然下跌 `-0.165%`，扣成本後仍虧損）。

### 5.7 學術文獻與盤後交易補充
- **正期望值日內突破文獻**（如 Zarattini/Barbon/Aziz 2024 美股 ORB、Gao et al. 2018 *JFE*、Wu/Syu et al. *IEEE Access* 台指期 TORB）皆仰賴極低成本與自動化市場（如期貨約 `0.01% ~ 0.02%`），難以直接套用到高摩擦成本的台股現股手動當沖（來回稅費約 `0.235%` + 滑價 + 執行延遲）。
- Barber, Lee, Liu & Odean (2014) 實證顯示僅 `< 1%` 台股當沖客能跨年度穩定賺取扣費後超額報酬。
- **盤後交易選項**：TWSE 盤後定價（`14:00–14:30`，收盤價隨機撮合）、盤後零股（`13:40–14:30`，限價 `14:30` 撮合）、期交所夜盤（`15:00–05:00`，結算日無夜盤且不適用當沖保證金減半）、券商盤前預約單。

---

## 6. 測試驗證與已知問題

- **已通過驗證**：
  - `backtest_v2.py --synthetic --commission-discount 0.3 --random-runs 50`：4 策略皆虧 `-0.584% ~ -0.663%`/筆（與隨機差異 `t = -0.40 ~ -1.14`），確認無未來函數洩漏。
  - 單元測試通過：`test_bt2_realism.py`（10/10）、`test_swing_study.py`（5/5）、`test_ma60_watch_0050.py`（4/4）、`test_closing_auction_study.py`（2/2）、`test_closing_auction_pooled.py`（3/3）、`test_closing_auction_advisor.py`（4/4）、`test_screener.py` + `test_monitor.py`（14/14）。
- **已知問題與踩坑**：
  - `test_v2_core.py:215`（`test_rvol_cache_and_screener_display`）直接讀取系統時間 `datetime.now()`，若在 `09:00` 整點執行會失敗（`4.67 != 2.0`）。
  - `models/closing_auction_model.json` 僅用 103 檔個股訓練，監控 ETF 時 `13:23` 建議器會顯示無昨日尾盤史（可透過 `--no-auction-advisor` 關閉，或後續重新訓練）。
  - `fubon_stock_screener.py --mode premarket` 曾偶發公司網路 SSL 憑證錯誤（`SSLCertVerificationError` against `openapi.twse.com.tw`）。
  - PowerShell 5.1 傳入未加引號的逗號分隔代號（如 `--symbols 00685L,...`）會誤截前導零與字母後綴，需加雙引號。
  - `swing_study.py` 初期曾有固定槽位除以縮水淨值造成的假槓桿問題，已修正為 `equity * 0.95 / max_slots` 並補上 `is_limit_up_close()` 過濾。

---

## 7. 後續可探索方向（待使用者決定）

1. **台指期低成本驗證**：確認富邦 API 是否支援台指期（`TX` / `MTX` / `TMF` 微台指）歷史分 K，回測 *IEEE Access* TORB 策略。
2. **`0050` 長期均線與定期定額比較**：補齊 `0050` / `00631L` 至最新日期，比較 `MA60` vs `MA120` vs `MA200` vs 定期定額（DCA）。
3. **尾盤 `13:25–13:29` 即時試撮提醒**：串接富邦即時試撮報價，偵測 `±1%` 異常跳動。
4. **選股與排程調整**：視需求決定是否重啟 `FubonVWAPMonitor` 排程，或替 ETF 選股加上 `--min-price` 避開低價跳動單位陷阱（如 `00664R`）。
5. **技術債修正**：將 `test_v2_core.py:215` 改為 mock 時間，並視情況排查 `truststore` 在公司憑證環境下的 SSL 錯誤。

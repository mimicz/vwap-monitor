# 交接文件（v3）：回測 v2、實盤對帳與策略研究

> 給 **Antigravity（AGY）**：接手前請完整讀過本文件。內容截至 **2026-12-21**，由 Claude Code 整理。
> 前兩份交接：`handoff.md`（監控初版）、`handoff_v2_rvol_vwap.md`（RVOL＋VWAP 通道）。
> 背景研究：`台股當沖實證策略研究v2.md`、`台股當沖實證策略研究 – Tab 1.md`（Sam 放的出場研究分頁）。

---

## 0. 先看這裡：三條紅線（不可違反）

1. **嚴禁任何自動下單**：不得呼叫 `place_order`、改單、刪單、條件單等下單／委託 API。所有程式只做行情查詢、帳務**查詢**、計算與推播。
   - 例外：`fetch_fills_fubon.py` 會用 `sdk.stock.filled_history` 查自己的成交紀錄（唯讀查詢）。它的測試 `test_fetch_fills.py` 有一項「唯讀守門」，原始碼若出現下單相關字樣就會失敗——不要移除這項測試。
   - Sam 曾討論「之後分階段開放自動下單（回測 → 紙上交易 → 半自動 → 全自動）」，**尚未決定**，在他明確同意前一律維持紅線。
2. **機密只放 `.env`**：帳密、憑證、LINE／Telegram Token 不得寫進程式、日誌或 commit。不要讀出 `.env` 內容貼到任何地方。
3. **真實交易資料不外流、不進版控**：`logs/fills_fubon.csv`、`logs/trips_fubon.csv`、`logs/realized_fubon_*.csv` 是 Sam 的真實成交，已被 `.gitignore` 排除。

---

## 1. 協作規則（Claude 與 AGY 共用同一個資料夾）

Sam 會同時請 Claude 和 AGY 做事，兩邊改的是**同一個工作目錄**。為避免互相覆蓋：

| 規則 | 說明 |
| :--- | :--- |
| 檔案分工 | **AGY**：`fubon_vwap_monitor.py`、`fubon_stock_screener.py`、`rvol_cache.py`、推播（`telegram_notify.py`、`windows_notify.py`、LINE）、`.bat`／排程。**Claude**：回測與研究程式（第 3 節的檔案）。要跨區修改，先請 Sam 協調。 |
| 改檔前 | 先跑 `git status`，看到不是自己改的變動，**不要還原、不要順手修**，回報給 Sam。 |
| Commit | **只 commit 自己改的檔案**（用 `git add <檔名>`，不要 `git add -A`／`git add .`）。小步提交、訊息寫清楚。 |
| 分支 | 目前都在 `main` 上工作。**沒有推送到 GitHub**（本機 `main` 比 `origin/main` 多 2 個 commit）；Sam 沒說之前不要 push。 |
| `*_AI*` 檔案 | Claude 端每次改檔會自動備份成 `xxx_AI.py`、`xxx_AI_日期.py`。已被 `.gitignore` 排除，**不要 commit、不要引用、不要當成正式程式**。 |

### 目前尚未 commit 的變動（截至 2026-12-21）

- AGY 的 LINE 推播開關：`.env.example`、`fubon_stock_screener.py`、`fubon_vwap_monitor.py`、`test_v2_core.py`（新增 `ENABLE_LINE_NOTIFY` 與 `--no-line`）。**請 AGY 自行確認後 commit**。
- Sam 放的 `台股當沖實證策略研究 – Tab 1.md`（是否入版控由 Sam 決定）。

---

## 2. Git 現況

```
7fe4ea8 (main)  Add overnight/intraday study, gap-fade backtest and loss-scaling study
07cc040         Add backtest v2, exit-rule study, fill fetch and trade reconciliation
23cb3e8 (origin/main) Initial commit
```

- `backtest-v2-and-reconcile`、`research-overnight-gap-scaling` 兩個分支內容都已在 `main`，可視為封存。
- Cowork 提供的原始 zip 封存在 `archive/cowork_20261214/`（已被 `.gitignore` 排除）。

---

## 3. 檔案地圖

### 3.1 原有（監控、選股、舊回測）

| 檔案 | 用途 | 備註 |
| :--- | :--- | :--- |
| `strategy_core.py` | 監控與回測**共用**的訊號核心（VWAP、±σ 通道、A/B 級多單、做空、出場） | 改這支會同時影響監控與所有回測，必須跑全部測試 |
| `fubon_vwap_monitor.py` | 盤中監控與推播 | 已加 `--exit-profile`（預設 `legacy` = 原行為）與 positions.txt 兩個選填欄位 |
| `fubon_stock_screener.py` | 盤前／早盤選股 | `fetch_data_fubon.py --make-pool` 會呼叫它 |
| `fubon_vwap_backtester.py` | **舊版**回測（訊號 K 收盤成交、無滑價） | 結果偏樂觀，**請改用 `backtest_v2.py`** |

### 3.2 回測 v2 與出場規則（來自 Cowork，已整合並修正）

| 檔案 | 用途 |
| :--- | :--- |
| `bt2_engine.py` | 逐根 K 棒模擬引擎：下一根開盤成交＋滑價、盤中停損、真實成本、樣本內外、隨機進場對照 |
| `bt2_strategies.py` | `vwap_push`、`vwap_v3`、`vwap_trail`、`orb` |
| `backtest_v2.py` | 回測主程式 |
| `exit_rules.py`、`bt2_exit_strategies.py`、`exit_study.py` | 出場規則（回測與監控共用）、同進場比較多種出場 |
| `monitor_exit_bridge.py` | 監控的 `--exit-profile` 用同一套 `exit_rules` |
| `tw_market.py` | 台股檔位、手續費（折扣、最低 20 元）、當沖稅、滑價 |
| `fetch_data_fubon.py` | 下載富邦歷史 5 分 K 到 `data/5m/` |
| `make_synthetic_data.py` | 隨機漫步假資料（檢查有沒有偷看未來） |

**Claude 對引擎做過的修正**（都有測試，不要改回去）：
- 限價停利預設要「**穿過停利價 1 檔**」才算成交（`--limit-fill touch` 可還原舊假設）。
- t 值改以**每日損益**計算（`t_stat_daily`），判讀結論與「贏過隨機進場」都用它；同日多筆交易彼此相關，逐筆 t 值會高估顯著性。
- 新增 `Strategy.preopen_entry()`：開盤當下就知道的資訊決定進場，在第一根 K 棒開盤成交；`EntryIntent.entry_slip_ticks` 可覆寫進場滑價（0 = 參與集合競價）。

### 3.3 實盤對帳

| 檔案 | 用途 |
| :--- | :--- |
| `fetch_fills_fubon.py` | **唯讀**下載自己的成交紀錄（`filled_history`，每段 30 天），存 `logs/fills_fubon.csv`，不存帳號 |
| `reconcile_fills.py` | 配對成一趟一趟的當沖、扣成本、紀律檢查、對齊推播算延遲與滑價，輸出 `logs/trips_fubon.csv` |

### 3.4 研究程式（2026-12-21 新增）

| 檔案 | 用途 |
| :--- | :--- |
| `overnight_study.py` | 報酬拆成「隔夜」與「盤中」；除權息日用證交所參考價；資料快取 `data/ex_rights_twse.json` |
| `gap_strategies.py`、`gap_study.py` | 開盤跳空策略與正式回測 |
| `scaling_study.py` | 虧損加碼（加倍攤平、反向加倍）在真實資料上的回測 |
| `pool.txt` | 股票池：102 檔（股價 10～100、昨量 ≥ 5,000 張，2026-12-21 的名單）＋ 0050、00631L |

---

## 4. 環境與執行注意事項

- **Windows + PowerShell 5.1（cp950）**。一律用 `.venv\Scripts\python.exe` 執行；輸出含中文時用 PowerShell，不要用 Git Bash。
- 用 `python -I`（隔離模式）時環境變數 `PYTHONUTF8` 會失效，印中文可能出現 `UnicodeEncodeError`，改用 `python -X utf8 -I`。
- **公司網路會攔截 HTTPS**：連證交所、LINE 時可能出現 `self-signed certificate`。專案用 `truststore.inject_into_ssl()`（改用 Windows 憑證庫）處理，新寫的連線程式也要加。2026-12-21 13:30 曾出現 LINE 網域解析失敗（DNS），屬網路問題。
- **不要在盤中、監控執行時另外登入富邦**：同帳號重複登入是否會踢掉監控連線尚未確認。下載歷史資料、抓成交紀錄都在 **13:35 以後**、監控結束後再跑。
- 富邦歷史分 K：最早到 **2023-05-23**；每次查詢區間要短於 1 年；查無資料回 404；限速每分鐘 60 次（程式已處理）。**分 K 成交量單位是「張」，日 K 是「股」**。
- 證交所除權息資料：`https://www.twse.com.tw/exchangeReport/TWT49U?startDate=YYYYMMDD&endDate=YYYYMMDD&response=json`（`/rwd/zh/` 新網址會回 404 頁面）。日期是民國格式。
- `data/`、`out/` 已被 `.gitignore` 排除，可用程式重新產生。目前 `data/5m/` 有 104 檔，期間 **2023-05-23 ～ 2026-12-18**（12/21 下載時當天分 K 尚未出現在歷史 API）。

---

## 5. 資料與市場細節（容易出錯的地方）

1. **K 棒時間是「開始時間」**：`09:00` 那根是 09:00–09:05。**沒有 13:25 那根**；`13:30` 那根是收盤集合競價（單一價格），用它出場不計買賣價差。
2. **昨收 vs 參考價**：CSV 的 `ref_price` 是前一天日 K 收盤。除權息日要改用證交所「除權息參考價」，否則股息會被算成隔夜下跌。開盤相對參考價跳動超過 ±10.5%（超過漲跌停）一定是分割、減資等事件，要排除。
3. **漲停鎖死要算進空單風險**：跳空大漲的股票有約 20% 收在漲停（一般日子 0.8%），空單很可能回補不了（券差、隔日強制買回、借券費最高 7%）。引擎用 `lock_penalty_pct`（預設 3%）估計，**任何做空策略都不能把它關掉來評估**。
4. **富邦 `order_type` 的 `DayTrade` 只標在「先賣後買」的賣單**；先買後賣的當沖兩邊都是 `Stock`。判斷當沖要用「同日同檔有買有賣」配對（`reconcile_fills.py` 已處理）。零股（不足 1000 股）不能當沖，配對時略過。
5. `sdk.accounting.realized_gains_and_loses` 不能指定日期，2026-12-14 實測**只回傳當天**，不能拿來查歷史；歷史一律用 `filled_history`。
6. **positions.txt 的方向要填對**：12/14 曾把 2409 多單（先買後賣）填成「空」，監控因此推播了方向相反的「空單停利 +1,040 元」，實際是虧 1,050 元。
7. 股票池是「今天」的名單 → 回測較早期間有**存活者偏差**，結果偏樂觀。

---

## 6. 測試

```powershell
.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py"
```

- 截至 2026-12-21：**117 個測試全部通過**（約 20～30 秒；`test_bt2`、`test_exit_rules` 會產生假資料）。
- `test_line.py`、`test_telegram.py` 是推播連線工具，被 discover 時只匯入、不會發訊息。
- 新功能建議先寫測試、看它失敗、再實作（第 3.2～3.4 節的程式都是這樣做的）。
- 若工作目錄出現 `test_*_AI.py`（Claude 的自動備份），discover 會重複執行它們——忽略即可，不要修改或 commit。

---

## 7. 常用指令（PowerShell，於專案資料夾）

```powershell
# 歷史資料（收盤後、監控結束後）
.venv\Scripts\python.exe fetch_data_fubon.py --make-pool pool.txt --pool-min-price 10 --pool-max-price 100 --pool-min-volume 5000
.venv\Scripts\python.exe fetch_data_fubon.py --symbols-file pool.txt --start 2023-05-23

# 回測 v2（手續費 3 折、滑價 1.5 檔＝實盤實測值）
.venv\Scripts\python.exe backtest_v2.py --data-dir data\5m --commission-discount 0.3 --slippage-ticks 1.5 --compare-original --orb-top-n 3 --export out
.venv\Scripts\python.exe exit_study.py --data-dir data\5m --commission-discount 0.3 --slippage-ticks 1.5 --side long

# 假資料自我檢查（所有策略都應小賠 ≈ 成本＋滑價）
.venv\Scripts\python.exe backtest_v2.py --synthetic --commission-discount 0.3

# 實盤對帳（收盤後）
.venv\Scripts\python.exe fetch_fills_fubon.py
.venv\Scripts\python.exe reconcile_fills.py --commission-discount 0.3 --since 2026-11-01

# 研究
.venv\Scripts\python.exe overnight_study.py --commission-discount 0.3 --export out\overnight
.venv\Scripts\python.exe gap_study.py --commission-discount 0.3
.venv\Scripts\python.exe scaling_study.py --commission-discount 0.3 --slippage-ticks 1.5
```

---

## 8. 研究結論（截至 2026-12-21）

**成本基準**：手續費 3 折＋當沖稅 0.15% ≈ 來回 0.24%；實盤推播→成交延遲中位數 62 秒、平均滑價 **1.33 檔**（回測用 1.5 檔）。20 元股票一檔 = 0.25%，滑價比手續費加稅還貴。

| 主題 | 結論 |
| :--- | :--- |
| 實盤對帳（11/06～12/14，34 趟，3 折） | 淨損 −46,096 元；勝率 47%、平均賺 804／平均賠 3,276。最大一筆 12/02 群創 27 張約 98 萬，虧 33,797 元。紀律違規：單筆虧超過 3,500 元 4 趟、單日超過 1 萬 1 天、部位超過 40 萬 5 趟、09:20 前進場 7 趟。只有 6 趟對得上推播（合計 −285 元）。 |
| 盤中 vs 隔夜（102 檔等權，2023-05～2026-12） | 隔夜 **+0.242%／日**（t 7.35），盤中 **−0.165%／日**（t −4.90），四年一致；0050 隔夜 +0.137%、盤中 +0.010%。**做多當沖是逆風**。 |
| 跳空大漲做空（開盤進、收盤出） | 快速分析看似 +0.25%／筆，但那是假設「收漲停也能回補」。正式回測把漲停鎖死算進去後，**所有門檻（2/3/4%）、停損、進場假設都為負**（集合競價進場 −0.21%，開盤後滑 1 檔 −0.39%）。跳空大跌做多也為負。 |
| 虧損加倍攤平／反向加倍（Sam 的策略 1、2） | 真實資料上**每一種組合、每一年都為負**：每次 −1,671～−2,651 元（對照「1 張抱到收盤」約 −190～−260 元），賺錢月 0%，最差一次約 −9.9 萬元。原因：加碼不產生優勢只放大成本，且有漲跌停、資金上限的尾部風險。 |
| 假資料自我檢查 | 回測引擎在隨機漫步資料上所有策略都小賠 ≈ 成本＋滑價，沒有偷看未來。 |

---

## 9. Sam 的目標與待決事項

**已確定的目標**（2026-12-20～21 與 Sam 討論）：
- **月月穩定**（不是每天都賺）＋**限制單日虧損**（1 萬元熔斷）。
- 期望值要用樣本外驗證：每筆淨期望 > 0、**每日損益 t ≥ 2**、贏過隨機進場；試過多少組參數要記錄。
- 偏好**只做多**；**可以留倉**（不限當沖）。
- 每天 3 筆以上的訊號，來自「多檔、每檔一趟」，不是同一檔反覆進出。

**等 Sam 決定（不要自行開始）**：
1. 研究方向是否**轉向持有幾天的波段策略**（隔夜報酬顯著為正、盤中為負）。若轉向，對照組必須是「買 0050 抱著」，並處理存活者偏差。
2. 當沖方向的候選方案：A＝RVOL 選股＋開盤區間突破、只做多、大盤濾網、寬停損、收盤競價出場；B＝強勢股回 VWAP 掛限價買；C＝指數 ETF 尾盤動能。Claude 建議先 A、C 當加分。
3. 是否分階段開放自動下單（見紅線 1）。

**已知待辦（技術）**：
- `backtest_v2.py` 尚未輸出「賺錢日比例、賺錢月比例、單日虧損停手模擬、每日筆數」這幾個 Sam 目標需要的指標。
- `README.md` 的專案結構與測試數（寫 26 項）尚未更新到 v3 狀態。
- `ExitWrappedStrategy` 沒有轉發 `preopen_entry`，若要把開盤進場策略套出場規則需補上。

---

*免責：以上為歷史資料統計與程式現況，不構成投資建議；是否交易與部位大小由 Sam 自行判斷。*

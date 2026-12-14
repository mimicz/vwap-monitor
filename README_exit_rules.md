# 出場規則：回測比較與監控推播

同一套出場規則（`exit_rules.py`）同時用在回測（`exit_study.py`）和監控推播（`fubon_vwap_monitor.py --exit-profile`），確保回測驗證的就是實盤推播的規則。只讀行情、只做計算，**沒有任何下單功能**。

## 檔案

| 檔案 | 說明 | 新增／修改 |
| :--- | :--- | :--- |
| `exit_rules.py` | 出場規則（純函式）與內建組合 `PRESETS` | 新增 |
| `bt2_exit_strategies.py` | 進場策略＋出場規則組合、分批出場、MFE／MAE 分析 | 新增 |
| `exit_study.py` | 同一組進場、比較多種出場（主程式） | 新增 |
| `monitor_exit_bridge.py` | 監控程式的持倉出場判斷 | 新增 |
| `test_exit_rules.py` | 單元測試 | 新增 |
| `bt2_engine.py` | 加入 ATR 距離停損、R 倍數停利、最少停損檔數、漲跌停鎖死、收盤競價、分批張數 | 修改（原檔 `bt2_engine_AI.py`） |
| `README_backtest_v2.md` | 更新已知限制 | 修改（原檔 `README_backtest_v2_AI.md`） |
| `fubon_vwap_monitor.py` | 加 `--exit-profile`、positions.txt 兩個選填欄位 | 修改（原檔 `fubon_vwap_monitor_AI.py`，差異見 `monitor_exit_profile.patch`） |

`fubon_vwap_monitor.py` 是依 GitHub 上 commit 23cb3e8 的版本修改的。如果你本機的版本改過，請不要直接覆蓋，改用 `git apply monitor_exit_profile.patch` 或手動比對。

## 內建出場組合

| 名稱 | 規則 |
| :--- | :--- |
| `fixed_1pct` | 完全照目前推播（+1% 停利、訊號 K 低點停損、收盤破 VWAP），只用在 VWAP 進場，當對照組 |
| `tp_1pct` | +1% 停利＋初始停損 |
| `eod` | 只有初始停損，13:20 前出場 |
| `eod_auction` | 只有初始停損，13:30 收盤集合競價出場（13:25 後只收限價 ROD） |
| `eod_wide` | 初始停損放寬到 0.25 × 日 ATR，抱到收盤 |
| `eod_close_stop` | 停損只看 5 分 K 收盤，盤中另掛 2 倍初始風險的災難停損 |
| `target_2r`、`target_3r` | 固定 2R、3R 停利 |
| `breakeven_1r` | 到 1R 後停損移到「成本＋來回成本」 |
| `chandelier_3` | 進場後最高價 − 3 × 5 分 K ATR，到 1R 才啟動 |
| `vwap_trail` | 價格在 VWAP 有利側時，停損跟到 VWAP 外一檔 |
| `vwap_close` | 收盤跌破（空單：站回）VWAP 才出場 |
| `noise_trail` | 整點、半點收盤跌回「噪音邊界與 VWAP 較緊者」出場 |
| `time_stop_6` | 6 根（30 分鐘）內沒到 0.5R 就出場 |
| `combo` | 保本 1R＋吊燈 3ATR＋時間停損 6 根 |
| `scale_2r_trail`、`scale_1r_eod` | 分批出場（各批張數加總等於總張數） |

所有組合的初始停損都至少離成交價 3 檔（`min_stop_ticks`），避免被價差和滑價吃掉。

## 回測步驟（Windows PowerShell，於專案資料夾）

```powershell
# 0. 單元測試＋假資料自我檢查（所有出場都應該小賠，約等於成本＋滑價）
.venv\Scripts\python.exe -m unittest test_bt2 test_exit_rules -v
.venv\Scripts\python.exe exit_study.py --synthetic

# 1. 真實資料（先用 fetch_data_fubon.py 下載），先只測多單、先測一小組出場
.venv\Scripts\python.exe exit_study.py --data-dir data\5m --commission-discount 0.28 --side long --exits fixed_1pct,eod,eod_wide,eod_auction,vwap_close --export out_exits

# 2. 壓力測試：稅率回到 0.3%、滑價 2 檔、同根一律先算停損；再用 --side short 測空單
.venv\Scripts\python.exe exit_study.py --data-dir data\5m --commission-discount 0.28 --tax-rate 0.003 --slippage-ticks 2 --intrabar pessimistic --side long --exits eod,eod_wide,vwap_close
```

讀結果：

- **只能用「樣本內」挑出場**，樣本外只用來驗證；樣本外少於 30 筆不下結論。
- **MFE／MAE 表**：拿你的訊號跟「隨機」那兩列比。訊號的 MFE／MAE 沒有明顯高於隨機，代表進場本身沒有方向，換什麼出場都救不回來。
- `fixed_1pct` 應該重現你實盤的虧損；如果沒有，先查回測和實盤哪裡不一樣。

## 監控推播

驗證過某組出場後才啟用：

```powershell
.venv\Scripts\python.exe fubon_vwap_monitor.py --exit-profile eod_wide --cost-pct 0.0023
```

或在 `.env` 加 `EXIT_PROFILE=eod_wide`。預設 `legacy` 和原本完全一樣。

positions.txt 每行：`代號,方向,成交均價[,張數[,進場時間,初始停損價]]`，例如：

```text
2409,多,30.15,6,09:35,29.80
```

- 進場時間：從成交那根的下一根開始追蹤最高、最低價。沒填時，從監控第一次看到這筆部位的下一根開始。
- 初始停損價：沒填時用 0.25 × 20 日平均振幅（沒有快取時 1%），且至少 3 檔。
- 啟用後會推播：初始停損與停利、停損上移的新價位（請同步更新券商條件單），以及觸及停損、停利、收盤破 VWAP、時間停損、收盤前出場的出場提醒。

固定停損、固定停利和 13:20 前平倉，可以改用富邦條件單在券商端執行（需先在 App 簽署條件單使用同意書）；VWAP、ATR 類規則仍要靠推播、人工下單。先賣後買能不能用條件單，富邦文件沒寫清楚，請先在測試環境確認或詢問富邦。

## 已知限制

- 5 分 K 內的走法是推估的；`--intrabar pessimistic` 可以改成同根一律先算停損。
- 沒有模擬瞬間價格穩定措施（偏離 5 分鐘均價 ±3.5% 暫停 2 分鐘），高振幅股票的停損可能偏樂觀。
- 漲停鎖死的 3% 不利估計是假設，可用 `EngineConfig.lock_penalty_pct` 調整。
- 監控用「20 日平均振幅 × 昨收」近似日 ATR，回測用真正的 14 日 ATR，兩者略有差異。

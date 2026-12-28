#!/usr/bin/env python3
"""
尾盤最後一盤（13:25~13:30）下單時機優化顧問 (closing_auction_advisor.py)
==========================================================================
用途：
  - 載入預先以 103 檔歷史資料訓練好的合併邏輯斯迴歸模型（models/closing_auction_model.json）
  - 供 fubon_vwap_monitor.py 在每日 13:23:30 左右（連續撮合結束 13:25:00 前約 90 秒）執行：
      1. 預測最後一盤純方向（p_up / p_down，以非平盤二元模型估計）
      2. 預測最後一盤甩尾風險（|r_auc| >= 1% 機率，超過 10% 時依 OOS 校準結果截斷避免過度自信）
  - **用途限定**：僅用於優化「原本就要買／賣」的下單時機（例如偏跌 >= 65% 時趁 13:24 前連續撮合先賣，
    或將買單改掛 13:30 集合競價），絕不可作為獨立進場訊號（獨立交易扣成本必賠）。

純 Python 運算與讀寫本機 JSON／CSV，不含任何下單功能。

訓練／更新模型指令：
  .venv\\Scripts\\python.exe closing_auction_advisor.py --train
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from bt2_engine import load_symbol_csv
from closing_auction_pooled import fit_logistic_l2_fast, load_pooled_rows, split_by_date_rows
from closing_auction_study import (
    FEATURE_NAMES, _is_third_wednesday, apply_standardizer, fit_standardizer,
    predict_proba, roc_auc, _sigmoid,
)
from strategy_core import Candle, compute_vwap_and_bands
from tw_market import tick_size

try:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "5m"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "closing_auction_model.json"

DEFAULT_DIR_THRESHOLD = 0.65
DEFAULT_VOL_THRESHOLD = 0.05
MAX_CALIBRATED_BIG_PROB = 0.10   # 依 103 檔 OOS 校準表：預測 >=10% 區間之實際發生率約 9.7%


@dataclass
class AuctionAdvice:
    symbol: str
    as_of_date: str
    price_now: float
    p_up: float             # 非平盤條件下，最後一盤上漲機率
    p_down: float           # 1 - p_up
    p_big_raw: float        # 原始模型預測 |r|>=1% 機率
    p_big_cal: float        # 校準截斷後之 |r|>=1% 機率（上限 10%）
    has_prior_history: bool
    is_msci_month_end: bool
    is_settlement_day: bool


def _is_month_end_last_2_weekdays(d: date) -> bool:
    """近似判斷是否為當月最後 2 個平日（供盤中即時使用，免查未來假日表）。"""
    nxt_weekdays = 0
    cur = d + timedelta(days=1)
    while cur.month == d.month:
        if cur.weekday() < 5:
            nxt_weekdays += 1
        cur += timedelta(days=1)
    return nxt_weekdays <= 1


def _is_msci_month_end_approx(d: date) -> bool:
    """MSCI 季度調整月（2/5/8/11）最後一個平日。"""
    if d.month not in (2, 5, 8, 11):
        return False
    cur = d + timedelta(days=1)
    while cur.month == d.month:
        if cur.weekday() < 5:
            return False
        cur += timedelta(days=1)
    return True


def load_auction_model(path: Path = DEFAULT_MODEL_PATH) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("feature_names") != FEATURE_NAMES:
            return None
        return data
    except Exception:
        return None


def load_symbol_auction_prior(
    symbol: str,
    *,
    before_date: Optional[str] = None,
    data_dir: Path = DATA_DIR,
) -> Optional[Tuple[float, float, float, float]]:
    """
    從本地 data/5m/{symbol}.csv 讀取前 10+ 個交易日的尾盤歷史特徵：
      回傳 (prev_abs_r_auc, prev_r_auc, hist_auc_vol_10d, prev_auc_vol_share)，
      找不到檔案或資料不足 10 天則回傳 None。
    """
    path = data_dir / f"{symbol}.csv"
    if not path.exists():
        return None
    try:
        raw = load_symbol_csv(path)
    except Exception:
        return None
    dates = [d for d in sorted(raw) if before_date is None or d < before_date]
    hist_r: List[float] = []
    last_share: Optional[float] = None
    for d in dates[-20:]:
        _, cs = raw[d]
        b20 = next((c for c in cs if c.time == "13:20"), None)
        b30 = next((c for c in cs if c.time == "13:30"), None)
        if b20 is None or b30 is None or b20.close <= 0 or b30.close <= 0:
            continue
        hist_r.append(b30.close / b20.close - 1.0)
        v_tot = sum(c.volume for c in cs)
        last_share = (b30.volume / v_tot) if v_tot > 0 else 0.0
    if len(hist_r) < 10 or last_share is None:
        return None
    recent10 = hist_r[-10:]
    return abs(hist_r[-1]), hist_r[-1], statistics.pstdev(recent10), last_share


def build_live_features(
    candles: Sequence[Candle],
    ref_price: float,
    *,
    as_of_date: str,
    prior: Optional[Tuple[float, float, float, float]],
    fallback_means: Sequence[float],
) -> Optional[Tuple[List[float], float, bool, bool]]:
    """用今日 <= 13:20 的 5 分 K（含盤中成型中 13:20 K 棒）組裝與訓練完全一致的 19 個特徵。"""
    pre = compute_vwap_and_bands([c for c in candles if c.time <= "13:20"])
    if len(pre) < 10:
        return None
    o0 = pre[0].open
    p20 = pre[-1].close
    if o0 <= 0 or p20 <= 0:
        return None
    vwap20 = pre[-1].vwap if pre[-1].vwap > 0 else p20
    hi = max(c.high for c in pre)
    lo = min(c.low for c in pre)
    rng = hi - lo
    rp = ref_price if ref_price > 0 else o0

    def _close_at(t: str) -> float:
        found = [c.close for c in pre if c.time <= t]
        return found[-1] if found else p20

    p_1305 = _close_at("13:05")
    p_1250 = _close_at("12:50")
    ret_ref = (p20 / rp - 1.0) if rp > 0 else 0.0
    late_bars = [c for c in pre if c.time >= "13:05"]
    earlier_bars = [c for c in pre if c.time < "13:05"]
    late_avg = statistics.fmean(c.volume for c in late_bars) if late_bars else 0.0
    early_avg = statistics.fmean(c.volume for c in earlier_bars) if earlier_bars else 0.0
    late_surge = (late_avg / early_avg) if early_avg > 0 else 1.0

    dt = date.fromisoformat(as_of_date)
    is_me = _is_month_end_last_2_weekdays(dt)
    is_msci = _is_msci_month_end_approx(dt)
    is_settle = _is_third_wednesday(dt)

    if prior is not None:
        prev_abs, prev_r, hist_vol, prev_share = prior
    else:
        prev_abs = fallback_means[FEATURE_NAMES.index("prev_abs_r_auc")]
        prev_r = fallback_means[FEATURE_NAMES.index("prev_r_auc")]
        hist_vol = fallback_means[FEATURE_NAMES.index("hist_auc_vol_10d")]
        prev_share = fallback_means[FEATURE_NAMES.index("prev_auc_vol_share")]

    feats = [
        (rng / o0) if o0 > 0 else 0.0,
        abs(ret_ref),
        1.0 if abs(ret_ref) >= 0.07 else 0.0,
        ret_ref,
        (p20 / o0 - 1.0) if o0 > 0 else 0.0,
        (p20 / p_1305 - 1.0) if p_1305 > 0 else 0.0,
        (p20 / p_1250 - 1.0) if p_1250 > 0 else 0.0,
        (p20 / vwap20 - 1.0) if vwap20 > 0 else 0.0,
        ((p20 - lo) / rng) if rng > 0 else 0.5,
        min(late_surge, 10.0),
        tick_size(p20) / p20,
        prev_abs,
        prev_r,
        hist_vol,
        prev_share,
        1.0 if dt.weekday() == 4 else 0.0,
        1.0 if is_me else 0.0,
        1.0 if is_msci else 0.0,
        1.0 if is_settle else 0.0,
    ]
    return feats, p20, is_msci, is_settle


def _predict_single(feats: Sequence[float], spec: dict) -> float:
    means = spec["means"]
    stds = spec["stds"]
    w = spec["weights"]
    z = w[0]
    for j in range(len(means)):
        z += w[j + 1] * ((feats[j] - means[j]) / stds[j])
    return _sigmoid(z)


def score_symbol_auction(
    symbol: str,
    candles: Sequence[Candle],
    ref_price: float,
    model: dict,
    *,
    as_of_date: str,
    prior: Optional[Tuple[float, float, float, float]] = None,
    use_local_prior: bool = True,
) -> Optional[AuctionAdvice]:
    if prior is None and use_local_prior:
        prior = load_symbol_auction_prior(symbol, before_date=as_of_date)
    dir_spec = model["dir_model"]
    vol_spec = model["vol_model"]
    built = build_live_features(
        candles,
        ref_price,
        as_of_date=as_of_date,
        prior=prior,
        fallback_means=dir_spec["means"],
    )
    if built is None:
        return None
    feats, p_now, is_msci, is_settle = built
    p_up = _predict_single(feats, dir_spec)
    p_big_raw = _predict_single(feats, vol_spec)
    p_big_cal = min(p_big_raw, MAX_CALIBRATED_BIG_PROB)
    return AuctionAdvice(
        symbol=symbol,
        as_of_date=as_of_date,
        price_now=p_now,
        p_up=p_up,
        p_down=1.0 - p_up,
        p_big_raw=p_big_raw,
        p_big_cal=p_big_cal,
        has_prior_history=(prior is not None),
        is_msci_month_end=is_msci,
        is_settlement_day=is_settle,
    )


def format_auction_advisory(
    advices: Sequence[AuctionAdvice],
    *,
    manual_symbols: Optional[Set[str]] = None,
    dir_thr: float = DEFAULT_DIR_THRESHOLD,
    vol_thr: float = DEFAULT_VOL_THRESHOLD,
) -> Optional[str]:
    """
    組裝 13:23 尾盤下單時機優化提醒（僅針對原本就有買賣／平倉需求之標的）：
      - 持股標的（positions.txt）一律優先顯示
      - 非持股但觸發方向信心 >= dir_thr 或甩尾風險 >= vol_thr 者一併列出
      - 其餘中性標的彙整筆數，維持手機推播精簡易讀
    """
    if not advices:
        return None
    held = manual_symbols or set()
    shown: List[AuctionAdvice] = []
    neutral_count = 0

    # 持股排前，其餘依方向偏離 0.5 與甩尾風險排序
    ordered = sorted(
        advices,
        key=lambda a: (0 if a.symbol in held else 1, -max(a.p_up, a.p_down), -a.p_big_cal),
    )
    for a in ordered:
        is_held = a.symbol in held
        strong_dir = a.p_up >= dir_thr or a.p_down >= dir_thr
        high_vol = a.p_big_cal >= vol_thr
        if is_held or strong_dir or high_vol:
            shown.append(a)
        else:
            neutral_count += 1

    if not shown:
        return None

    lines = ["⏱️【13:23 尾盤最後一盤｜下單時機優化參考】"]
    if any(a.is_msci_month_end for a in shown):
        lines.append("⚠️ 今日為 MSCI 調整月月底，歷史尾盤 ±1% 甩尾機率約平日 4.4 倍。")
    elif any(a.is_settlement_day for a in shown):
        lines.append("ℹ️ 今日為台指期結算日，尾盤波動略高於平日。")

    for a in shown:
        tag = "📌持股 " if a.symbol in held else ""
        prior_note = "" if a.has_prior_history else "（無昨日尾盤史）"
        risk_str = f"甩尾≥1%約 {a.p_big_cal * 100:.1f}%"
        if a.p_big_raw > MAX_CALIBRATED_BIG_PROB:
            risk_str += "（高風險封頂）"

        if a.p_down >= dir_thr:
            dir_line = f"偏跌 {a.p_down * 100:.0f}% → 有賣單趁 13:24 前先賣；有買單可改掛 13:30"
        elif a.p_up >= dir_thr:
            dir_line = f"偏漲 {a.p_up * 100:.0f}% → 有買單趁 13:24 前先買；有賣單可改掛 13:30"
        else:
            dir_line = f"方向中性（漲 {a.p_up * 100:.0f}% / 跌 {a.p_down * 100:.0f}%）"

        if a.p_big_cal >= vol_thr:
            vol_note = f"\n    ⚡ {risk_str}：當沖未平部位勿賭最後一盤"
        else:
            vol_note = f"｜{risk_str}"
        lines.append(f"• {tag}{a.symbol}（現價 {a.price_now:.2f}）{prior_note}\n    {dir_line}{vol_note}")

    if neutral_count > 0:
        lines.append(f"（另有 {neutral_count} 檔觀察股目前方向與波動風險皆為中性）")
    lines.append("※ 僅供優化既有買賣單執行時機（省價差用），不可作獨立進場訊號。")
    return "\n".join(lines)


def train_and_save_model(
    data_dir: Path = DATA_DIR,
    out_path: Path = DEFAULT_MODEL_PATH,
) -> dict:
    """用本地 data/5m/ 所有個股訓練部署版模型（同時記錄 60/40 嚴格時序 OOS 指標）。"""
    print(f"載入 {data_dir} 訓練合併模型...")
    all_rows, n_syms = load_pooled_rows(data_dir)
    is_rows, oos_rows, split_date = split_by_date_rows(all_rows, 0.60)
    dates = sorted({r.date for r in all_rows})

    # 1. 記錄 60/40 OOS 驗證指標
    is_nf = [r for r in is_rows if r.r_auc != 0]
    oos_nf = [r for r in oos_rows if r.r_auc != 0]
    md_is, sd_is = fit_standardizer([r.features for r in is_nf])
    wd_val = fit_logistic_l2_fast(apply_standardizer([r.features for r in is_nf], md_is, sd_is),
                                  [1 if r.r_auc > 0 else 0 for r in is_nf], l2=100.0)
    dir_oos_auc = roc_auc(
        [1 if r.r_auc > 0 else 0 for r in oos_nf],
        predict_proba(apply_standardizer([r.features for r in oos_nf], md_is, sd_is), wd_val),
    )

    mv_is, sv_is = fit_standardizer([r.features for r in is_rows])
    wv_val = fit_logistic_l2_fast(apply_standardizer([r.features for r in is_rows], mv_is, sv_is),
                                  [1 if abs(r.r_auc) >= 0.01 else 0 for r in is_rows], l2=50.0)
    vol_oos_auc = roc_auc(
        [1 if abs(r.r_auc) >= 0.01 else 0 for r in oos_rows],
        predict_proba(apply_standardizer([r.features for r in oos_rows], mv_is, sv_is), wv_val),
    )

    # 2. 用全量最新歷史擬合部署權重
    all_nf = [r for r in all_rows if r.r_auc != 0]
    md_all, sd_all = fit_standardizer([r.features for r in all_nf])
    wd_all = fit_logistic_l2_fast(apply_standardizer([r.features for r in all_nf], md_all, sd_all),
                                  [1 if r.r_auc > 0 else 0 for r in all_nf], l2=100.0)

    mv_all, sv_all = fit_standardizer([r.features for r in all_rows])
    wv_all = fit_logistic_l2_fast(apply_standardizer([r.features for r in all_rows], mv_all, sv_all),
                                  [1 if abs(r.r_auc) >= 0.01 else 0 for r in all_rows], l2=50.0)

    artifact = {
        "feature_names": FEATURE_NAMES,
        "meta": {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "n_symbols": n_syms,
            "date_start": dates[0],
            "date_end": dates[-1],
            "n_rows_all": len(all_rows),
            "n_rows_non_flat": len(all_nf),
            "oos_split_date": split_date,
            "oos_dir_auc_non_flat": round(dir_oos_auc, 4),
            "oos_vol_auc_1pct": round(vol_oos_auc, 4),
            "vol_prob_cap": MAX_CALIBRATED_BIG_PROB,
        },
        "dir_model": {
            "target": "r_auc > 0 (non-flat only)",
            "l2": 100.0,
            "means": [round(x, 8) for x in md_all],
            "stds": [round(x, 8) for x in sd_all],
            "weights": [round(x, 8) for x in wd_all],
        },
        "vol_model": {
            "target": "|r_auc| >= 0.01",
            "l2": 50.0,
            "means": [round(x, 8) for x in mv_all],
            "stds": [round(x, 8) for x in sv_all],
            "weights": [round(x, 8) for x in wv_all],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已存模型：{out_path}")
    print(f"  樣本：{n_syms} 檔｜{dates[0]} ~ {dates[-1]}（{len(all_rows):,} 筆，非平盤 {len(all_nf):,} 筆）")
    print(f"  60/40 OOS 驗證：方向 AUC={dir_oos_auc:.3f}｜波動≥1% AUC={vol_oos_auc:.3f}")
    return artifact


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="尾盤最後一盤下單時機優化顧問（模型訓練與檢查）")
    ap.add_argument("--train", action="store_true", help="重新訓練並輸出 models/closing_auction_model.json")
    ap.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args(argv)
    if args.train:
        train_and_save_model(DATA_DIR, Path(args.out))
        return 0
    m = load_auction_model(Path(args.out))
    if m is None:
        print(f"尚未建立模型：{args.out}（請先執行 --train）")
        return 1
    print(json.dumps(m["meta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

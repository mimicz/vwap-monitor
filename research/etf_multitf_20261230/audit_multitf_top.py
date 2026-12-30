#!/usr/bin/env python3
"""深度稽核多週期回測與 ML 表現最佳的幾個候選：檢查每日分佈、拔除最佳日、Ridge 權重與 slip=1.0。"""
from __future__ import annotations

import math
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import etf_multitf_ml as m

raw_1m = m.load_all_1m(min_days=25)
all_dates = sorted({d for df in raw_1m.values() for d in df["date"].unique()})
eff_dates = all_dates[10:]
tr_end = eff_dates[int(len(eff_dates) * 0.60)]
va_end = eff_dates[int(len(eff_dates) * 0.80)]

_panel = {}


def panel_for(tf: int) -> pd.DataFrame:
    """同一週期只建一次；換週期時先釋放前一個，避免佔用記憶體。"""
    if tf not in _panel:
        _panel.clear()
        _panel[tf] = m.build_panel_for_tf(raw_1m, tf)
    return _panel[tf]


def daily_audit(label: str, rets: np.ndarray, dates: np.ndarray):
    df = pd.DataFrame({"d": dates, "r": rets})
    g = df.groupby("d").agg(n=("r", "size"), mean_r=("r", "mean"), sum_r=("r", "sum"))
    n_days = len(g)
    if n_days == 0:
        print(f"  {label}: NO TRADES"); return
    mu_trade = float(np.mean(rets))
    mu_day = float(g["mean_r"].mean())
    med_day = float(g["mean_r"].median())
    win_d = float((g["mean_r"] > 0).mean() * 100)
    sd_d = float(g["mean_r"].std(ddof=1)) if n_days > 1 else 0.0
    t_d = mu_day / (sd_d / math.sqrt(n_days)) if sd_d > 0 else 0.0
    best_d = g["mean_r"].idxmax()
    worst_d = g["mean_r"].idxmin()
    ex_best = g.drop(index=best_d)["mean_r"].mean() if n_days > 1 else 0.0
    print(
        f"  {label:<32} 筆={len(rets):>4} 天={n_days:>2} 勝日={win_d:>4.0f}% | "
        f"筆均={mu_trade:>+6.3f}% 日均={mu_day:>+6.3f}% 日中位={med_day:>+6.3f}% t={t_d:>+5.2f} | "
        f"最賺日={best_d}({g.loc[best_d,'mean_r']:+.2f}%,{int(g.loc[best_d,'n'])}筆) "
        f"去最賺日={ex_best:>+6.3f}% 最虧日={worst_d}({g.loc[worst_d,'mean_r']:+.2f}%)"
    )

def audit_ridge(tf: int, side_val: int, side_lbl: str, mh, thr_mode: str, slip: float):
    panel = panel_for(tf)
    elig = (panel["min_idx"] >= 5) & (panel["min_idx"] <= 210) & panel["avg_range_10d"].notna()
    feat_cols = [c for c in m.FEATURE_COLS if c in panel.columns]
    elig_mask = elig.to_numpy(dtype=bool)
    y_full = m.compute_outcomes_panel(panel, side=side_val, tp_pct=None, sl_pct=None, max_hold_min=mh, slip_ticks=slip, eval_mask=elig_mask)
    sub_idx = np.flatnonzero(elig_mask)
    sub = panel.iloc[sub_idx].copy().reset_index(drop=True)
    sub["_ret"] = y_full[sub_idx]
    X_all = sub[feat_cols].to_numpy(dtype=np.float32)
    X_all = np.where(np.isfinite(X_all), X_all, np.nan)
    dates = sub["date"].to_numpy()
    m_tr = dates <= tr_end
    m_va = (dates > tr_end) & (dates <= va_end)
    m_te = dates > va_end
    tr_idx = np.flatnonzero(m_tr & np.isfinite(sub["_ret"].to_numpy()))
    if len(tr_idx) > 250_000:
        rng = np.random.default_rng(42)
        tr_idx = np.sort(rng.choice(tr_idx, size=250_000, replace=False))
    med = np.nanmedian(X_all[tr_idx], axis=0); med = np.where(np.isfinite(med), med, 0.0)
    X_imp = np.where(np.isnan(X_all), med, X_all)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_imp[tr_idx])
    X_sc = sc.transform(X_imp)
    ridge = Ridge(alpha=1000.0).fit(X_tr, sub["_ret"].to_numpy()[tr_idx])
    preds = ridge.predict(X_sc)
    thr = 0.0 if thr_mode == "pred>0%" else float(np.quantile(preds[m_va & np.isfinite(sub["_ret"].to_numpy())], 0.99))
    print(f"\n=== [{tf}m Ridge {side_lbl} hold={mh or 'EOD'} {thr_mode} slip={slip}] (thr={thr:+.4f}%) ===")
    for nm, mm in (("Val ", m_va), ("Test", m_te)):
        r, d = m.first_per_day(sub, mm & (preds > thr), "_ret")
        daily_audit(nm, r, d)
    # 檢查每組 Top 權重
    coefs = ridge.coef_
    top_i = np.argsort(np.abs(coefs))[::-1][:8]
    print("  Top 8 Ridge 標準化權重:", ", ".join(f"{feat_cols[k]}({coefs[k]:+.3f})" for k in top_i))
    # 檢查只取 Test，若改用每日總損益（最多 3 筆）與去除 0050/海外 ETF
    r_te, d_te = m.first_per_day(sub, m_te & (preds > thr), "_ret")
    idx_te = np.flatnonzero(m_te & (preds > thr))
    seen = set()
    rows_te = []
    for s, d, rv, pv, tm in zip(sub["symbol"].to_numpy()[idx_te], sub["date"].to_numpy()[idx_te], sub["_ret"].to_numpy()[idx_te], preds[idx_te], sub["time"].to_numpy()[idx_te]):
        if not np.isfinite(rv) or (s, d) in seen:
            continue
        seen.add((s, d))
        rows_te.append((s, d, tm, pv, rv))
    df_te = pd.DataFrame(rows_te, columns=["sym", "date", "time", "pred", "ret"])
    if not df_te.empty:
        # 區分台股原型/主動 ETF vs 海外 ETF
        df_tw = df_te[~df_te["sym"].isin(m.OVERSEAS)]
        if not df_tw.empty:
            daily_audit("Test(僅台股ETF)", df_tw["ret"].to_numpy(), df_tw["date"].to_numpy())
        top3 = df_te.sort_values(["date", "pred"], ascending=[True, False]).groupby("date").head(3)
        daily_audit("Test(日限最高分3檔)", top3["ret"].to_numpy(), top3["date"].to_numpy())

    # 3-fold chronological walk-forward check on same model
    print("  [Walk-Forward 3 段交叉檢驗]")
    n_e = len(eff_dates)
    cuts = [int(n_e * 0.4), int(n_e * 0.6), int(n_e * 0.8), n_e]
    for fi in range(3):
        t_cut = eff_dates[cuts[fi] - 1]
        v_end = eff_dates[cuts[fi + 1] - 1]
        f_tr = np.flatnonzero((dates <= t_cut) & np.isfinite(sub["_ret"].to_numpy()))
        if len(f_tr) > 250_000:
            rng = np.random.default_rng(42)
            f_tr = np.sort(rng.choice(f_tr, size=250_000, replace=False))
        f_te = (dates > t_cut) & (dates <= v_end)
        med_f = np.nanmedian(X_all[f_tr], axis=0); med_f = np.where(np.isfinite(med_f), med_f, 0.0)
        Xi = np.where(np.isnan(X_all), med_f, X_all)
        scf = StandardScaler()
        m_f = Ridge(alpha=1000.0).fit(scf.fit_transform(Xi[f_tr]), sub["_ret"].to_numpy()[f_tr])
        pr_f = m_f.predict(scf.transform(Xi))
        th_f = 0.0 if thr_mode == "pred>0%" else float(np.quantile(pr_f[f_tr], 0.99))
        rf, dfd = m.first_per_day(sub, f_te & (pr_f > th_f), "_ret")
        daily_audit(f"  Fold{fi+1} ({t_cut}~{v_end})", rf, dfd)

audit_ridge(1, -1, "SHORT", 30, "pred>0%", 0.5)
audit_ridge(1, -1, "SHORT", 30, "pred>0%", 1.0)
audit_ridge(3, +1, "LONG", None, "ValTop1%", 0.5)
audit_ridge(5, +1, "LONG", None, "ValTop1%", 0.5)

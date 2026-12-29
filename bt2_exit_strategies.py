#!/usr/bin/env python3
"""
把「進場策略」和「出場規則」組合起來回測 (bt2_exit_strategies.py)
==========================================================================
  ExitWrappedStrategy(進場策略, ExitProfile)：沿用進場策略的訊號，出場改由 exit_rules.evaluate_exit 決定。
  run_scale_out(...)：分批出場（例如一半 2R 停利、一半移動停損），各批分開下單、成本分開算，最後合併成一筆。
  excursion_stats(...)：每筆交易進場後 N 根內的最大有利／最大不利幅度（以 R 計），用來決定停損停利要放多遠。

純運算，無網路、無下單。
"""

from __future__ import annotations

import statistics
from dataclasses import replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from bt2_engine import DayData, EngineConfig, EntryIntent, Position, Strategy, Trade, run_strategy
from exit_rules import ExitContext, ExitProfile, ExitTracker, _better


def exit_context(day: DayData, cfg: Optional[EngineConfig] = None) -> ExitContext:
    return ExitContext(
        daily_atr=day.atr14,
        day_open=day.candles[0].open if day.candles else 0.0,
        prev_close=day.ref_price,
        noise_baseline=day.noise_baseline,
        cost_pct=cfg.cost.round_trip_rate() if cfg is not None else 0.0,
        symbol=day.symbol,
    )


class ExitWrappedStrategy(Strategy):
    """進場照原策略，出場照 ExitProfile。profile.name == 'fixed_1pct' 時完全沿用原策略出場（對照組）。"""

    def __init__(self, base: Strategy, profile: ExitProfile):
        self.base = base
        self.profile = profile
        self.name = f"{base.name}+{profile.name}"
        self.entry_start = base.entry_start
        self.entry_end = base.entry_end
        self.passthrough = profile.name == "fixed_1pct"
        self._trackers: Dict[tuple, ExitTracker] = {}

    def wants_day(self, day: DayData) -> bool:
        return self.base.wants_day(day)

    def _adapt(self, day: DayData, it: Optional[EntryIntent]) -> Optional[EntryIntent]:
        if it is None or self.passthrough:
            return it
        p = self.profile
        if p.init_stop == "atr":
            if day.atr14:
                it.stop_loss, it.sl_pct, it.sl_dist = None, None, p.init_stop_value * day.atr14
        elif p.init_stop == "pct":
            it.stop_loss, it.sl_dist, it.sl_pct = None, None, p.init_stop_value
        elif p.init_stop == "none":
            it.stop_loss, it.sl_pct, it.sl_dist = None, None, None
        it.take_profit = None
        it.tp_pct = p.target_pct
        it.tp_r = p.target_r
        it.min_sl_ticks = p.min_stop_ticks
        return it

    def preopen_entry(self, day: DayData) -> Optional[EntryIntent]:
        return self._adapt(day, self.base.preopen_entry(day))

    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        return self._adapt(day, self.base.entry_signal(day, i))

    def build_intent(self, day: DayData, i: int, side: str, label: str) -> EntryIntent:
        return self._adapt(day, self.base.build_intent(day, i, side, label))  # type: ignore[return-value]

    def exit_signal(self, day: DayData, i: int, pos: Position, cfg: EngineConfig) -> Optional[str]:
        if self.passthrough:
            return self.base.exit_signal(day, i, pos, cfg)
        key = (day.symbol, day.date, pos.side, pos.entry_index, pos.entry_price)
        tr = self._trackers.get(key)
        if tr is None:
            if len(self._trackers) > 64:
                self._trackers.clear()
            tr = ExitTracker(self.profile, side=pos.side, entry_price=pos.entry_price,
                             init_stop=pos.initial_stop, entry_index=pos.entry_index, ctx=exit_context(day, cfg))
            self._trackers[key] = tr
        st = tr.state(day.candles, i)
        if self.profile.stop_on_close:
            pos.stop_loss = st.disaster_stop   # 盤中只掛較遠的災難停損，一般停損改由收盤判斷
        else:
            pos.stop_loss = _better(pos.side, pos.stop_loss, st.stop)
        return st.close_exit


def cfg_for(profile: ExitProfile, cfg: EngineConfig) -> EngineConfig:
    return replace(cfg, time_exit=profile.eod_time)


def run_exit(base: Strategy, profile: ExitProfile, days: Iterable[DayData], cfg: EngineConfig) -> List[Trade]:
    return run_strategy(ExitWrappedStrategy(base, profile), list(days), cfg_for(profile, cfg))


def run_scale_out(
    base: Strategy,
    legs: Sequence[Tuple[float, ExitProfile]],
    days: Iterable[DayData],
    cfg: EngineConfig,
    name: str,
) -> List[Trade]:
    """分批出場：每一批用自己的出場規則與 fraction × 金額，最後依同一次進場合併。"""
    days = list(days)
    merged: Dict[Tuple[str, str, str, str], Trade] = {}
    risk_tot: Dict[Tuple[str, str, str, str], float] = {}
    cum = 0.0
    for frac, prof in legs:
        leg_cfg = replace(cfg_for(prof, cfg), lot_slice=(cum, min(1.0, cum + frac)))
        cum += frac
        for t in run_strategy(ExitWrappedStrategy(base, prof), days, leg_cfg):
            k = (t.symbol, t.date, t.entry_time, t.side)
            risk = (abs(t.net / t.r_multiple) if t.r_multiple not in (None, 0) else 0.0)
            if k not in merged:
                merged[k] = replace(t, strategy=f"{base.name}+{name}", exit_reason=t.exit_reason)
                risk_tot[k] = risk
            else:
                m = merged[k]
                tot_sh = m.shares + t.shares
                merged[k] = replace(
                    m,
                    shares=tot_sh,
                    exit_price=round((m.exit_price * m.shares + t.exit_price * t.shares) / tot_sh, 4),
                    exit_time=max(m.exit_time, t.exit_time),
                    exit_reason=f"{m.exit_reason}／{t.exit_reason}",
                    gross=round(m.gross + t.gross, 1),
                    commission=m.commission + t.commission,
                    tax=m.tax + t.tax,
                    net=round(m.net + t.net, 1),
                    mfe_pct=max(m.mfe_pct, t.mfe_pct),
                    mae_pct=min(m.mae_pct, t.mae_pct),
                    bars_held=max(m.bars_held, t.bars_held),
                )
                risk_tot[k] += risk
    out = []
    for k, t in merged.items():
        notional = t.entry_price * t.shares
        r = risk_tot.get(k, 0.0)
        out.append(replace(t, ret_pct=round(t.net / notional * 100, 4) if notional else 0.0,
                           r_multiple=round(t.net / r, 3) if r > 0 else None))
    out.sort(key=lambda t: (t.date, t.entry_time, t.symbol))
    return out


# ---------------------------------------------------------------------------
# MFE／MAE（最大有利／最大不利）分析
# ---------------------------------------------------------------------------


def excursion_stats(
    trades: Sequence[Trade],
    day_index: Dict[Tuple[str, str], DayData],
    horizons: Sequence[int] = (3, 6, 12, 24),
    eod_time: str = "13:20",
) -> Dict[str, Dict[str, float]]:
    """
    以每筆交易的進場價與初始風險 R，計算進場後 N 根 K 棒內（以及到收盤）的 MFE、MAE（R 為單位）。
    trades 需來自有初始停損的回測（r_multiple 不為 None）。
    回傳 {期間: {...統計...}}；edge_ratio = 平均 MFE ÷ 平均 |MAE|，> 1 代表進場後價格平均往有利方向走得比較遠。
    """
    out: Dict[str, Dict[str, float]] = {}
    rows: Dict[str, List[Tuple[float, float]]] = {}
    for t in trades:
        day = day_index.get((t.symbol, t.date))
        if day is None or not t.r_multiple:
            continue
        risk_ps = abs(t.net / t.r_multiple) / t.shares if t.shares else 0.0
        if risk_ps <= 0:
            continue
        idx = next((j for j, c in enumerate(day.candles) if c.time == t.entry_time), None)
        if idx is None:
            continue
        s = 1 if t.side == "LONG" else -1
        last = max((j for j, c in enumerate(day.candles) if c.time <= eod_time), default=len(day.candles) - 1)
        for h in list(horizons) + ["收盤"]:
            end = last if h == "收盤" else min(last, idx + int(h) - 1)
            if end < idx:
                continue
            seg = day.candles[idx:end + 1]
            hi = max(c.high for c in seg)
            lo = min(c.low for c in seg)
            mfe = ((hi - t.entry_price) if s > 0 else (t.entry_price - lo)) / risk_ps
            mae = ((lo - t.entry_price) if s > 0 else (t.entry_price - hi)) / risk_ps
            rows.setdefault(str(h), []).append((mfe, mae))
    for h, lst in rows.items():
        mfes = [a for a, _ in lst]
        maes = [b for _, b in lst]
        avg_mae = statistics.fmean(abs(x) for x in maes)
        out[h] = {
            "n": len(lst),
            "avg_mfe_r": statistics.fmean(mfes),
            "avg_mae_r": -avg_mae,
            "edge_ratio": statistics.fmean(mfes) / avg_mae if avg_mae > 0 else float("inf"),
            "p_mfe_1r": sum(1 for x in mfes if x >= 1) / len(lst),
            "p_mfe_2r": sum(1 for x in mfes if x >= 2) / len(lst),
            "p_mfe_3r": sum(1 for x in mfes if x >= 3) / len(lst),
            "p_mae_1r": sum(1 for x in maes if x <= -1) / len(lst),
        }
    return out

#!/usr/bin/env python3
"""
回測 v2 策略集 (bt2_strategies.py)
==========================================================================
  vwap_push  ：你現在照推播操作的版本——進場沿用 strategy_core.py 訊號；
               停利 = 訊號收盤 +1%（可調）、停損 = 跌破訊號 K 低點（B 級用前一根低點），
               收盤跌破 VWAP 也出場。
  vwap_v3    ：舊版回測程式的出場規則（2.5% 停利、+2σ 停利、1.8% 停損、跌破 VWAP），
               但改成「下一根開盤」執行。
  vwap_trail ：同樣進場，不設停利；停損放訊號 K 低點，收盤跌破 VWAP 才出場（讓獲利奔跑）。
  orb        ：開盤 5 分鐘區間突破＋相對量能選股（參考 Zarattini, Barbon & Aziz 2024
               "A Profitable Day Trading Strategy for the U.S. Equity Market"）：
               第一根 5 分 K 收紅只做多、收黑只做空；觸價單掛在第一根高／低點外一檔；
               停損 = 14 日 ATR × 10%（可改成區間另一端）；不設停利，收盤前出場。

所有策略只會看到「截至第 i 根收盤」的資料。純運算，無網路、無下單。
"""

from __future__ import annotations

from typing import Optional

from bt2_engine import DayData, EngineConfig, EntryIntent, Position, Strategy
from strategy_core import StrategyParams, evaluate_bar_signals
from tw_market import round_to_tick, tick_size


class VwapCoreStrategy(Strategy):
    """沿用使用者 strategy_core.evaluate_bar_signals 的進場訊號，出場依 exit_mode 而定。"""

    def __init__(
        self,
        exit_mode: str = "push",
        *,
        allow_long: bool = True,
        allow_short: bool = True,
        tp_pct: float = 1.0,
        sl_pct: Optional[float] = None,
        min_rvol: Optional[float] = None,
        require_tag: Optional[str] = None,
        params: Optional[StrategyParams] = None,
        v3_tp_pct: float = 2.5,
        v3_hard_stop_pct: float = 1.8,
        v3_target_net: float = 4_500.0,
        v3_max_loss: float = 3_500.0,
    ) -> None:
        assert exit_mode in ("push", "v3", "trail")
        self.exit_mode = exit_mode
        self.name = f"vwap_{exit_mode}"
        self.allow_long = allow_long
        self.allow_short = allow_short
        self.tp_pct = tp_pct
        self.sl_pct = sl_pct
        self.min_rvol = min_rvol
        self.require_tag = require_tag
        self.params = params or StrategyParams()
        self.entry_start = self.params.entry_start_hhmm
        self.entry_end = self.params.last_entry_hhmm
        self.v3_tp_pct = v3_tp_pct
        self.v3_hard_stop_pct = v3_hard_stop_pct
        self.v3_target_net = v3_target_net
        self.v3_max_loss = v3_max_loss
        self._cache_key = None
        self._early_high = 0.0

    # ---- 每日前置 ----
    def wants_day(self, day: DayData) -> bool:
        if self.require_tag and not day.tags.get(self.require_tag):
            return False
        return True

    def _early_high_for(self, day: DayData) -> float:
        key = (day.symbol, day.date)
        if key != self._cache_key:
            early = [c for c in day.candles if c.time < self.params.entry_start_hhmm] or day.candles[:4]
            self._early_high = max(c.high for c in early)
            self._cache_key = key
        return self._early_high

    # ---- 進場 ----
    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        if i < 1:
            return None
        cs = day.candles
        raw, _ = evaluate_bar_signals(
            cs, i,
            ref_price=day.ref_price,
            open_price=cs[0].open,
            early_high=self._early_high_for(day),
            params=self.params,
            is_monitor_mode=False,
            has_real_volume=True,
        )
        t = cs[i].time
        pick = None
        if self.allow_long and t <= self.params.last_entry_hhmm:
            pick = next((s for s in raw if s.direction == "LONG"), None)
        if pick is None and self.allow_short and t <= self.params.short_end_hhmm:
            pick = next((s for s in raw if s.direction == "SHORT"), None)
        if pick is None:
            return None
        if self.min_rvol is not None:
            rv = day.rvol_at(i)
            if rv is None or rv < self.min_rvol:
                return None
        return self.build_intent(day, i, pick.direction, pick.signal_type)

    def build_intent(self, day: DayData, i: int, side: str, label: str) -> EntryIntent:
        cs = day.candles
        curr, prev = cs[i], cs[i - 1] if i >= 1 else cs[i]
        it = EntryIntent(side=side, label=label, signal_index=i)
        if self.exit_mode == "v3":
            return it  # v3 全部用收盤判斷出場
        # 停損價：A 級／隨機用本根低（高）點，B 級與做空用前一根低（高）點；跌破再多一檔才算破
        if side == "LONG":
            ref_low = prev.low if label.startswith("B級") else curr.low
            it.stop_loss = round_to_tick(ref_low - tick_size(ref_low), "down")
        else:
            ref_high = prev.high
            it.stop_loss = round_to_tick(ref_high + tick_size(ref_high), "up")
        if self.sl_pct is not None:
            it.stop_loss, it.sl_pct = None, self.sl_pct
        if self.exit_mode == "push":
            # 推播上的「停利預估價」是以訊號收盤價 ±1% 計算
            if side == "LONG":
                it.take_profit = round_to_tick(curr.close * (1 + self.tp_pct / 100.0), "up")
            else:
                it.take_profit = round_to_tick(curr.close * (1 - self.tp_pct / 100.0), "down")
        return it

    # ---- 收盤判斷的出場（下一根開盤執行）----
    def exit_signal(self, day: DayData, i: int, pos: Position, cfg: EngineConfig) -> Optional[str]:
        c = day.candles[i]
        broke_vwap = (c.close < c.vwap) if pos.side == "LONG" else (c.close > c.vwap)
        if self.exit_mode in ("push", "trail"):
            if broke_vwap:
                return "收盤跌破VWAP" if pos.side == "LONG" else "收盤站回VWAP"
            return None

        # v3：照抄舊版 backtest_single_day 的出場判斷順序
        sign = 1 if pos.side == "LONG" else -1
        pnl_pct = (c.close - pos.entry_price) / pos.entry_price * 100.0 * sign
        gross = (c.close - pos.entry_price) * pos.shares * sign
        commission, tax = cfg.cost.round_trip(pos.side, pos.entry_price, c.close, pos.shares)
        est_cost = commission + tax
        net = gross - est_cost
        if pos.side == "LONG":
            band_hit = c.upper_2 > 0 and (c.high >= c.upper_2 or c.close >= c.upper_2)
        else:
            band_hit = c.lower_2 > 0 and (c.low <= c.lower_2 or c.close <= c.lower_2)
        if pnl_pct >= self.v3_tp_pct or net >= self.v3_target_net:
            return "達標停利"
        if band_hit and gross > est_cost:
            return "通道±2σ停利"
        if pnl_pct <= -self.v3_hard_stop_pct or net <= -self.v3_max_loss:
            return "硬停損"
        if broke_vwap:
            return "VWAP停損"
        return None


class OrbStrategy(Strategy):
    """開盤 5 分鐘區間突破（Opening Range Breakout）＋相對量能選股。"""

    def __init__(
        self,
        *,
        or_bars: int = 1,
        entry_expire: str = "11:00",
        stop_mode: str = "atr",        # atr | range
        atr_frac: float = 0.10,
        target_r: Optional[float] = None,
        allow_short: bool = True,
        require_tag: Optional[str] = "orb_selected",
    ) -> None:
        self.name = "orb"
        self.or_bars = or_bars
        self.entry_expire = entry_expire
        self.stop_mode = stop_mode
        self.atr_frac = atr_frac
        self.target_r = target_r
        self.allow_short = allow_short
        self.require_tag = require_tag
        self.entry_start = "09:05"
        self.entry_end = entry_expire

    def wants_day(self, day: DayData) -> bool:
        if len(day.candles) <= self.or_bars or day.candles[0].time != "09:00":
            return False
        if self.require_tag and not day.tags.get(self.require_tag):
            return False
        if self.stop_mode == "atr" and not day.atr14:
            return False
        return True

    def _risk(self, day: DayData, or_high: float, or_low: float) -> float:
        if self.stop_mode == "atr" and day.atr14:
            return max(day.atr14 * self.atr_frac, tick_size(or_high))
        return or_high - or_low + 2 * tick_size(or_high)

    def entry_signal(self, day: DayData, i: int) -> Optional[EntryIntent]:
        if i != self.or_bars - 1:
            return None
        rng = day.candles[: self.or_bars]
        first_open, last_close = rng[0].open, rng[-1].close
        or_high = max(c.high for c in rng)
        or_low = min(c.low for c in rng)
        if last_close > first_open:
            side = "LONG"
            trigger = round_to_tick(or_high + tick_size(or_high), "up")
        elif last_close < first_open and self.allow_short:
            side = "SHORT"
            trigger = round_to_tick(or_low - tick_size(or_low), "down")
        else:
            return None
        risk = self._risk(day, or_high, or_low)
        if side == "LONG":
            sl = round_to_tick(trigger - risk, "down") if self.stop_mode == "atr" else round_to_tick(or_low - tick_size(or_low), "down")
            tp = round_to_tick(trigger + self.target_r * (trigger - sl), "up") if self.target_r else None
        else:
            sl = round_to_tick(trigger + risk, "up") if self.stop_mode == "atr" else round_to_tick(or_high + tick_size(or_high), "up")
            tp = round_to_tick(trigger - self.target_r * (sl - trigger), "down") if self.target_r else None
        return EntryIntent(
            side=side, label="ORB突破做多" if side == "LONG" else "ORB跌破做空",
            order="stop", trigger=trigger, expire_time=self.entry_expire,
            stop_loss=sl, take_profit=tp, signal_index=i,
        )

    def build_intent(self, day: DayData, i: int, side: str, label: str) -> EntryIntent:
        """隨機對照組：同方向、同樣的停損距離（ATR×比例），市價進場。"""
        c = day.candles[i]
        risk = self._risk(day, c.high, c.low)
        pct = risk / c.close * 100.0 if c.close > 0 else 1.0
        it = EntryIntent(side=side, label=label, signal_index=i, sl_pct=pct)
        if self.target_r:
            it.tp_pct = pct * self.target_r
        return it


def build_strategy(name: str, **kw) -> Strategy:
    if name == "vwap_push":
        return VwapCoreStrategy("push", **kw)
    if name == "vwap_v3":
        return VwapCoreStrategy("v3", **kw)
    if name == "vwap_trail":
        return VwapCoreStrategy("trail", **kw)
    if name == "orb":
        return OrbStrategy(**kw)
    raise ValueError(f"未知策略：{name}")


STRATEGY_HELP = {
    "vwap_push": "現行推播版：訊號進場、+1% 限價停利、破訊號 K 低點停損、收盤破 VWAP 出場",
    "vwap_v3": "舊版回測出場規則（2.5%/+2σ 停利、1.8% 停損、破 VWAP），改為下一根開盤執行",
    "vwap_trail": "同訊號進場、不設停利、破訊號 K 低點停損、收盤破 VWAP 才出場",
    "orb": "開盤 5 分鐘區間突破＋RVOL 前 N 名選股、ATR×10% 停損、收盤前出場",
}

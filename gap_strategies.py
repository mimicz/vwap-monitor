#!/usr/bin/env python3
"""
開盤跳空策略 (gap_strategies.py)
==========================================================================
GapFadeStrategy：開盤相對參考價跳空超過門檻時，於開盤反向進場，抱到收盤集合競價（time_exit="13:30"）。
  - direction="up"  ：跳空大漲 ≥ min_gap → 做空（賭開高走低）
  - direction="down"：跳空大跌 ≥ min_gap → 做多（賭開低走高）
  - 跳空幅度 ≥ max_gap（接近漲跌停）不做：容易鎖死、也不一定掛得進去
  - 參考價：有證交所除權息參考價（ex_map）就用它，否則用昨收
  - entry_slip_ticks：0 = 參與開盤集合競價（要靠試撮預估開盤價，偏樂觀）；None = 用回測設定的滑價（開盤後才下單）
  - stop_pct：停損放在開盤價外 x%（None = 不設，只靠收盤出場）

只用開盤當下已知的資訊（開盤價、昨收／參考價），不偷看未來。純運算，無網路、無下單。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from bt2_engine import DayData, EntryIntent, Strategy
from tw_market import round_to_tick


class GapFadeStrategy(Strategy):
    def __init__(
        self,
        *,
        min_gap: float = 0.02,
        max_gap: float = 0.09,
        direction: str = "up",
        stop_pct: Optional[float] = None,
        entry_slip_ticks: Optional[float] = None,
        ex_map: Optional[Dict[Tuple[str, str], float]] = None,
        name: Optional[str] = None,
    ) -> None:
        assert direction in ("up", "down")
        self.min_gap = min_gap
        self.max_gap = max_gap
        self.direction = direction
        self.stop_pct = stop_pct
        self.entry_slip_ticks = entry_slip_ticks
        self.ex_map = ex_map or {}
        self.name = name or f"gap_{direction}_{min_gap * 100:g}"
        self.entry_start = "09:00"
        self.entry_end = "09:00"

    def gap(self, day: DayData) -> Optional[float]:
        if not day.candles or day.candles[0].time != "09:00":
            return None
        ref = self.ex_map.get((day.symbol, day.date)) or day.ref_price
        if not ref or ref <= 0:
            return None
        return day.candles[0].open / ref - 1.0

    def _signed_gap(self, day: DayData) -> Optional[float]:
        g = self.gap(day)
        if g is None:
            return None
        return g if self.direction == "up" else -g

    def wants_day(self, day: DayData) -> bool:
        g = self._signed_gap(day)
        return g is not None and self.min_gap <= g < self.max_gap

    def preopen_entry(self, day: DayData) -> Optional[EntryIntent]:
        if not self.wants_day(day):
            return None
        o = day.candles[0].open
        side = "SHORT" if self.direction == "up" else "LONG"
        sl = None
        if self.stop_pct:
            sl = (round_to_tick(o * (1 + self.stop_pct), "up", symbol=day.symbol) if side == "SHORT"
                  else round_to_tick(o * (1 - self.stop_pct), "down", symbol=day.symbol))
        word = "大漲做空" if side == "SHORT" else "大跌做多"
        return EntryIntent(side=side, label=f"跳空{word}≥{self.min_gap * 100:g}%", stop_loss=sl,
                           entry_slip_ticks=self.entry_slip_ticks)

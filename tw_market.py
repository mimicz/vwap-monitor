#!/usr/bin/env python3
"""
台股交易規則與成本模型 (tw_market.py)
==========================================================================
- 升降單位（tick size）、依檔位計算滑價
- 現股當沖真實成本：手續費（含折扣與最低 20 元）＋ 當沖證交稅（賣出時課徵）
- 純運算模組，不含任何網路請求或下單邏輯
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

# 台股上市櫃股票升降單位（價格區間上限, tick）
_TICK_TABLE = (
    (10.0, 0.01),
    (50.0, 0.05),
    (100.0, 0.10),
    (500.0, 0.50),
    (1000.0, 1.00),
    (float("inf"), 5.00),
)

# TWSE/TPEx 受益憑證（ETF／主動式 ETF／槓反 ETF／債券 ETF）官方升降單位：
# 未滿 50 元為 0.01 元，50 元以上一律 0.05 元（《受益憑證買賣辦法》第 7 條）
_ETF_TICK_TABLE = (
    (50.0, 0.01),
    (float("inf"), 0.05),
)

_ETF_CODE_RE = re.compile(r"00[0-9]{2,4}[A-Z]?")


def is_etf_symbol(symbol: Optional[str]) -> bool:
    """判斷是否為台股 ETF 代號（含主動式 A、槓反 L/R、債券 B）。"""
    if not symbol:
        return False
    return bool(_ETF_CODE_RE.fullmatch(symbol.strip().upper()))


def tick_size(price: float, symbol: Optional[str] = None) -> float:
    """回傳該價位的升降單位；傳入 ETF 代號時改用 ETF 官方檔位（<50: 0.01、≥50: 0.05）。"""
    table = _ETF_TICK_TABLE if is_etf_symbol(symbol) else _TICK_TABLE
    for upper, tick in table:
        if price < upper:
            return tick
    return table[-1][1]


def round_to_tick(price: float, mode: str = "nearest", symbol: Optional[str] = None) -> float:
    """將價格進位到合法檔位。mode: nearest / up / down。"""
    if price <= 0:
        return 0.0
    tick = tick_size(price, symbol=symbol)
    steps = round(price / tick, 8)
    if mode == "up":
        steps = math.ceil(steps)
    elif mode == "down":
        steps = math.floor(steps)
    else:
        steps = round(steps)
    return round(steps * tick, 2)


def apply_slippage(
    price: float,
    ticks: float,
    adverse_direction: int,
    symbol: Optional[str] = None,
) -> float:
    """
    依檔位加上滑價。adverse_direction=+1 代表成交價變高（買進吃虧），-1 代表成交價變低（賣出吃虧）。
    ticks 可為小數（例如 0.5 代表平均吃半檔價差）。
    """
    if ticks <= 0 or price <= 0:
        return price
    return round(price + adverse_direction * ticks * tick_size(price, symbol=symbol), 4)


@dataclass
class CostModel:
    """
    現股當沖成本模型。
    - commission_discount：手續費折數，例如 2.8 折填 0.28；月退型折讓在經濟上等同折扣，一樣填折數。
    - day_trade_tax_rate：現股當沖證交稅 0.15%（減半優惠目前適用至 2027-12-31），只在賣出那一筆課徵。
    - slippage_ticks：每次以市價（或觸價）成交時，不利方向的平均滑價檔數；限價停利單不計滑價。
    """

    commission_rate: float = 0.001425
    commission_discount: float = 1.0
    min_commission: int = 20
    day_trade_tax_rate: float = 0.0015
    slippage_ticks: float = 1.0

    def commission(self, notional: float) -> int:
        fee = math.floor(notional * self.commission_rate * self.commission_discount)
        return max(self.min_commission, fee)

    def tax(self, sell_notional: float) -> int:
        return math.floor(sell_notional * self.day_trade_tax_rate)

    def round_trip(self, side: str, entry_price: float, exit_price: float, shares: int) -> tuple[int, int]:
        """回傳 (手續費合計, 證交稅)。多單：賣出在出場；空單（先賣後買）：賣出在進場。"""
        entry_notional = entry_price * shares
        exit_notional = exit_price * shares
        commission = self.commission(entry_notional) + self.commission(exit_notional)
        sell_notional = exit_notional if side == "LONG" else entry_notional
        return commission, self.tax(sell_notional)

    def round_trip_rate(self) -> float:
        """不含滑價、忽略最低手續費時的來回成本比例（方便估算損益兩平）。"""
        return self.commission_rate * self.commission_discount * 2 + self.day_trade_tax_rate


def breakeven_win_rate(avg_win: float, avg_loss: float) -> float:
    """給定平均賺、平均賠（皆為正數），回傳打平所需勝率。"""
    if avg_win <= 0 and avg_loss <= 0:
        return float("nan")
    return avg_loss / (avg_win + avg_loss)

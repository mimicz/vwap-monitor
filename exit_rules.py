#!/usr/bin/env python3
"""
出場規則（回測與監控共用）(exit_rules.py)
==========================================================================
純函式、無狀態：只要給「今天的 5 分 K、進場那根的位置、進場價、初始停損」，
就能在任何一根 K 棒收盤時算出：
  - 下一根要用的盤中停損價（只會往有利方向移動）
  - 停利價（若有）
  - 是否要在收盤後出場（例如收盤跌破 VWAP、時間停損），於下一根開盤執行
回測（bt2_exit_strategies.py）與監控（fubon_vwap_monitor.py 的持倉出場）呼叫同一個函式，
確保兩邊規則一致。

名詞：
  R    = 每股初始風險 = |進場價 − 初始停損價|
  MFE  = 進場後最大有利幅度（以 R 計）

不含任何網路請求或下單邏輯。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

from tw_market import round_to_tick, tick_size


@dataclass(frozen=True)
class ExitProfile:
    name: str
    desc: str = ""
    # ---- 初始停損 ----
    init_stop: str = "strategy"        # strategy=用進場策略給的｜atr=日 ATR×倍數｜pct=固定 %｜none
    init_stop_value: float = 0.0
    min_stop_ticks: float = 3.0        # 初始停損至少離進場價幾檔（太近會被買賣價差與滑價吃掉）
    stop_on_close: bool = False        # True=停損只看 5 分 K 收盤（收破才在下一根開盤出場）
    disaster_mult: float = 2.0         # stop_on_close 時，盤中仍掛「初始風險 × 倍數」的災難停損
    # ---- 停利 ----
    target_r: Optional[float] = None   # 停利 = 進場價 ± target_r × R（限價）
    target_pct: Optional[float] = None # 停利 = 進場價 ± x %（限價）
    # ---- 保本 ----
    breakeven_r: Optional[float] = None    # 最大有利達 x R 後，停損移到成本 + buffer 檔
    breakeven_buffer_ticks: float = 1.0    # 保本價 = 成本 ± max(此檔數, 來回成本) —— 確保保本出場不倒賠手續費與稅
    # ---- 移動停損 ----
    trail_atr_mult: Optional[float] = None  # 吊燈停損：進場後最高價 − k × 5 分 K ATR
    trail_atr_bars: int = 14
    trail_activate_r: Optional[float] = None  # 最大有利達 x R 才啟動吊燈停損（None=一進場就啟動）
    trail_vwap: bool = False                # 盤中停損跟隨 VWAP（價格在 VWAP 有利側時才生效）
    vwap_close_exit: bool = False           # 收盤跌破（空單：站回）VWAP → 下一根開盤出場
    noise_trail: bool = False               # 收盤跌回「噪音邊界與 VWAP 較緊者」→ 下一根開盤出場
    noise_check_minutes: int = 30           # 噪音邊界只在整點／半點檢查（論文作法）；5 = 每根都檢查
    # ---- 時間停損 ----
    time_stop_bars: Optional[int] = None    # 進場後滿 N 根 K 棒…
    time_stop_min_r: float = 0.0            # …最大有利仍未達 x R 就出場
    # ---- 收盤前出場 ----
    eod_time: str = "13:15"                 # 此 K 棒收盤出場；"13:30" = 收盤集合競價


@dataclass
class ExitContext:
    """當天、開盤前或開盤當下就知道的資訊。"""
    daily_atr: Optional[float] = None               # 前 14 日 ATR（元）；監控可用 20 日平均振幅 × 昨收 代替
    day_open: float = 0.0                           # 今日開盤價
    prev_close: float = 0.0                         # 昨收（噪音邊界錨點：做多取開盤與昨收較高者）
    cost_pct: float = 0.0                           # 來回成本比例（例如 0.0023），保本價會涵蓋它
    noise_baseline: Optional[Dict[str, float]] = None  # 前 14 日各時點 |收盤/開盤 − 1| 的平均（小數）
    symbol: Optional[str] = None                    # 標的代號（傳入 ETF 代號時使用 ETF 官方升降單位）


@dataclass
class ExitState:
    stop: Optional[float]
    target: Optional[float]
    close_exit: Optional[str]
    risk_per_share: float
    mfe_r: float
    notes: List[str] = field(default_factory=list)
    disaster_stop: Optional[float] = None


# ---------------------------------------------------------------------------


def _sign(side: str) -> int:
    return 1 if side == "LONG" else -1


def enforce_min_stop(
    side: str,
    entry_price: float,
    stop: Optional[float],
    min_ticks: float,
    symbol: Optional[str] = None,
) -> Optional[float]:
    """停損距離不足 min_ticks 檔時往外推。"""
    if stop is None or min_ticks <= 0:
        return stop
    need = min_ticks * tick_size(entry_price, symbol=symbol)
    if side == "LONG" and entry_price - stop < need:
        return round_to_tick(entry_price - need, "down", symbol=symbol)
    if side == "SHORT" and stop - entry_price < need:
        return round_to_tick(entry_price + need, "up", symbol=symbol)
    return stop


def initial_stop_price(profile: ExitProfile, side: str, entry_price: float,
                       strategy_stop: Optional[float], ctx: ExitContext) -> Optional[float]:
    """依設定算出初始停損價（已進位到合法檔位、且至少 min_stop_ticks 檔）。"""
    s = _sign(side)
    if profile.init_stop == "strategy":
        return enforce_min_stop(side, entry_price, strategy_stop, profile.min_stop_ticks, symbol=ctx.symbol)
    if profile.init_stop == "none":
        return None
    if profile.init_stop == "atr":
        if not ctx.daily_atr:
            return strategy_stop
        dist = max(profile.init_stop_value * ctx.daily_atr, tick_size(entry_price, symbol=ctx.symbol))
    elif profile.init_stop == "pct":
        dist = entry_price * profile.init_stop_value / 100.0
    else:
        raise ValueError(f"未知初始停損模式：{profile.init_stop}")
    raw = entry_price - s * dist
    return enforce_min_stop(
        side,
        entry_price,
        round_to_tick(raw, "down" if side == "LONG" else "up", symbol=ctx.symbol),
        profile.min_stop_ticks,
        symbol=ctx.symbol,
    )


def target_price(
    profile: ExitProfile,
    side: str,
    entry_price: float,
    init_stop: Optional[float],
    symbol: Optional[str] = None,
) -> Optional[float]:
    if profile.target_pct is not None:
        raw = entry_price * (1 + _sign(side) * profile.target_pct / 100.0)
        return round_to_tick(raw, "up" if side == "LONG" else "down", symbol=symbol)
    if profile.target_r is None or init_stop is None:
        return None
    risk = abs(entry_price - init_stop)
    if risk <= 0:
        return None
    raw = entry_price + _sign(side) * profile.target_r * risk
    return round_to_tick(raw, "up" if side == "LONG" else "down", symbol=symbol)


def intraday_atr(candles: Sequence, i: int, n: int) -> float:
    """5 分 K 的 ATR（含開盤跳空第一根用高低差）。"""
    lo = max(0, i - n + 1)
    trs = []
    for j in range(lo, i + 1):
        c = candles[j]
        if j == 0:
            trs.append(c.high - c.low)
        else:
            pc = candles[j - 1].close
            trs.append(max(c.high - c.low, abs(c.high - pc), abs(c.low - pc)))
    return sum(trs) / len(trs) if trs else 0.0


def _better(side: str, a: Optional[float], b: Optional[float]) -> Optional[float]:
    """回傳對持倉較有利（較緊）的停損價。"""
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b) if side == "LONG" else min(a, b)


def _noise_edge(ctx: ExitContext, t: str, side: str) -> Optional[float]:
    if not ctx.noise_baseline or ctx.day_open <= 0:
        return None
    mv = ctx.noise_baseline.get(t)
    if mv is None:
        return None
    pc = ctx.prev_close if ctx.prev_close > 0 else ctx.day_open
    if side == "LONG":
        return max(ctx.day_open, pc) * (1 + mv)
    return min(ctx.day_open, pc) * (1 - mv)


def _is_check_bar(t: str, every_minutes: int) -> bool:
    """K 棒（以開始時間標記）收在 every_minutes 的整數倍時為 True；例如 30 分 → 09:25、09:55 那兩根。"""
    if every_minutes <= 5:
        return True
    try:
        h, m = int(t[:2]), int(t[3:5])
    except ValueError:
        return True
    return ((h * 60 + m + 5) % every_minutes) == 0


class ExitTracker:
    """
    逐根更新的出場狀態（回測用，避免每根都從進場重算）。
    evaluate_exit() 是它的無狀態版本：從進場那根一路 step 到第 i 根，結果完全相同。
    """

    def __init__(self, profile: ExitProfile, *, side: str, entry_price: float,
                 init_stop: Optional[float], entry_index: int, ctx: Optional[ExitContext] = None):
        self.p = profile
        self.side = side
        self.s = _sign(side)
        self.entry_price = entry_price
        self.init_stop = init_stop
        self.entry_index = entry_index
        self.ctx = ctx or ExitContext()
        r = abs(entry_price - init_stop) if init_stop is not None else entry_price * 0.01
        self.risk = max(r, tick_size(entry_price, symbol=self.ctx.symbol))
        self.stop = init_stop
        self.best = entry_price
        self.mfe_r = 0.0
        self.be_done = False
        self.notes: List[str] = []
        self.last_i = entry_index - 1

    def step(self, candles: Sequence, j: int) -> None:
        """納入第 j 根 K 棒（收盤後），更新下一根要用的停損價。"""
        if j <= self.last_i:
            return
        self.last_i = j
        p, side, s = self.p, self.side, self.s
        c = candles[j]
        self.best = max(self.best, c.high) if side == "LONG" else min(self.best, c.low)
        self.mfe_r = max(self.mfe_r, (self.best - self.entry_price) * s / self.risk)

        if p.breakeven_r is not None and self.mfe_r >= p.breakeven_r:
            buf = max(p.breakeven_buffer_ticks * tick_size(self.entry_price, symbol=self.ctx.symbol),
                      self.entry_price * self.ctx.cost_pct)
            be = self.entry_price + s * buf
            be = round_to_tick(be, "up" if side == "LONG" else "down", symbol=self.ctx.symbol)
            new = _better(side, self.stop, be)
            if new != self.stop and not self.be_done:
                self.notes.append(f"{c.time} 停損移到保本 {be:.2f}")
                self.be_done = True
            self.stop = new

        if p.trail_atr_mult is not None and (p.trail_activate_r is None or self.mfe_r >= p.trail_activate_r):
            atr = intraday_atr(candles, j, p.trail_atr_bars)
            if atr > 0:
                ch = self.best - s * p.trail_atr_mult * atr
                ch = round_to_tick(ch, "down" if side == "LONG" else "up", symbol=self.ctx.symbol)
                self.stop = _better(side, self.stop, ch)

        if p.trail_vwap and getattr(c, "vwap", 0) > 0:
            on_good_side = c.close > c.vwap if side == "LONG" else c.close < c.vwap
            if on_good_side:
                vs = round_to_tick(c.vwap - s * tick_size(c.vwap, symbol=self.ctx.symbol),
                                   "down" if side == "LONG" else "up", symbol=self.ctx.symbol)
                self.stop = _better(side, self.stop, vs)

    def state(self, candles: Sequence, i: int) -> ExitState:
        """第 i 根收盤時的完整出場判斷（會先 step 到 i）。"""
        for j in range(max(self.entry_index, self.last_i + 1), i + 1):
            self.step(candles, j)
        p, side = self.p, self.side
        c = candles[i]
        close_exit: Optional[str] = None
        if p.stop_on_close and self.stop is not None:
            if (side == "LONG" and c.close <= self.stop) or (side == "SHORT" and c.close >= self.stop):
                close_exit = "收盤跌破停損" if side == "LONG" else "收盤站上停損"
        if close_exit is None and p.vwap_close_exit and getattr(c, "vwap", 0) > 0:
            if (side == "LONG" and c.close < c.vwap) or (side == "SHORT" and c.close > c.vwap):
                close_exit = "收盤跌破VWAP" if side == "LONG" else "收盤站回VWAP"
        if close_exit is None and p.noise_trail and _is_check_bar(c.time, p.noise_check_minutes):
            edge = _noise_edge(self.ctx, c.time, side)
            vw = getattr(c, "vwap", 0) or None
            level = _better(side, edge, vw)
            if level is not None and ((side == "LONG" and c.close < level) or (side == "SHORT" and c.close > level)):
                close_exit = "跌回噪音邊界／VWAP" if side == "LONG" else "站回噪音邊界／VWAP"
        if close_exit is None and p.time_stop_bars is not None:
            if (i - self.entry_index + 1) >= p.time_stop_bars and self.mfe_r < p.time_stop_min_r:
                close_exit = f"時間停損（{p.time_stop_bars} 根未達 {p.time_stop_min_r:g}R）"
        notes = list(self.notes)
        if self.stop is not None and self.init_stop is not None and self.stop != self.init_stop:
            notes.append(f"目前停損 {self.stop:.2f}（原 {self.init_stop:.2f}）")
        tgt = target_price(p, side, self.entry_price, self.init_stop, symbol=self.ctx.symbol)
        disaster = None
        if p.stop_on_close:
            raw = self.entry_price - self.s * p.disaster_mult * self.risk
            disaster = round_to_tick(raw, "down" if side == "LONG" else "up", symbol=self.ctx.symbol)
        return ExitState(stop=self.stop, target=tgt, close_exit=close_exit,
                         risk_per_share=self.risk, mfe_r=round(self.mfe_r, 3), notes=notes,
                         disaster_stop=disaster)


def evaluate_exit(
    profile: ExitProfile,
    *,
    side: str,
    entry_price: float,
    init_stop: Optional[float],
    candles: Sequence,
    entry_index: int,
    i: int,
    ctx: Optional[ExitContext] = None,
) -> ExitState:
    """
    無狀態版本（監控程式用）：在第 i 根 K 棒收盤時評估出場。
    candles 需含 vwap 欄位（strategy_core.compute_vwap_and_bands）；entry_index = 成交那一根。
    """
    tr = ExitTracker(profile, side=side, entry_price=entry_price, init_stop=init_stop,
                     entry_index=entry_index, ctx=ctx)
    return tr.state(candles, i)


# ---------------------------------------------------------------------------
# 預設出場組合（依研究整理；參數可在回測中調整，但請只看樣本內調）
# ---------------------------------------------------------------------------

PRESETS: Dict[str, ExitProfile] = {
    p.name: p
    for p in [
        ExitProfile("fixed_1pct", "對照組：+1% 停利、策略原停損（你目前的做法）",
                    init_stop="strategy"),   # +1% 停利由 bt2 runner 以 tp_pct 處理
        ExitProfile("tp_1pct", "+1% 停利＋初始停損（不看 VWAP）", target_pct=1.0),
        ExitProfile("eod", "只有初始停損，抱到收盤前出場",
                    eod_time="13:15"),
        ExitProfile("eod_auction", "只有初始停損，收盤集合競價出場（13:30）",
                    eod_time="13:30"),
        ExitProfile("eod_wide", "初始停損放寬到 0.25×日 ATR，抱到收盤前出場",
                    init_stop="atr", init_stop_value=0.25),
        ExitProfile("eod_close_stop", "停損只看 5 分 K 收盤（收破才出場），抱到收盤前",
                    stop_on_close=True),
        ExitProfile("target_2r", "固定 2R 停利＋初始停損", target_r=2.0),
        ExitProfile("target_3r", "固定 3R 停利＋初始停損", target_r=3.0),
        ExitProfile("breakeven_1r", "到 1R 後停損移到保本，抱到收盤", breakeven_r=1.0),
        ExitProfile("chandelier_3", "吊燈停損：最高價 − 3×5 分 K ATR（到 1R 才啟動）",
                    trail_atr_mult=3.0, trail_activate_r=1.0),
        ExitProfile("vwap_trail", "停損跟隨 VWAP（價格在 VWAP 有利側時）", trail_vwap=True),
        ExitProfile("vwap_close", "收盤跌破 VWAP 才出場", vwap_close_exit=True),
        ExitProfile("noise_trail", "收盤跌回噪音邊界與 VWAP 較緊者即出場（Beat the Market）",
                    noise_trail=True),
        ExitProfile("time_stop_6", "進場 6 根（30 分鐘）內沒到 0.5R 就出場，否則抱到收盤",
                    time_stop_bars=6, time_stop_min_r=0.5),
        ExitProfile("combo", "保本 1R＋吊燈 3ATR＋時間停損 6 根",
                    breakeven_r=1.0, trail_atr_mult=3.0, trail_activate_r=1.0,
                    time_stop_bars=6, time_stop_min_r=0.5),
    ]
}


def with_init_stop(profile: ExitProfile, mode: str, value: float = 0.0) -> ExitProfile:
    return replace(profile, init_stop=mode, init_stop_value=value)

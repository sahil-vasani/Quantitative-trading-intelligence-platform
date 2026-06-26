"""
Shared dataclasses for signals, orders, positions, and trades.
This is the data-contract between Stage 24, 25, and 27.
No external dependencies — only stdlib.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Optional
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────────

class SignalDirection(str, Enum):
    BUY  = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OrderStatus(str, Enum):
    PENDING   = "PENDING"
    FILLED    = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED   = "EXPIRED"


class PositionStatus(str, Enum):
    OPEN   = "OPEN"
    CLOSED = "CLOSED"


class ExitReason(str, Enum):
    STOP_LOSS   = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    SIGNAL_EXIT = "SIGNAL_EXIT"
    TIME_EXIT   = "TIME_EXIT"
    MANUAL      = "MANUAL"


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class Signal:
    """Parsed row from data/signals/combined_signals.csv"""
    date:          date
    stock:         str
    signal:        str          # BUY | HOLD | SELL
    direction:     str          # BUY | SELL
    position_pct:  float        # fraction of portfolio to allocate
    entry_price:   float
    stop_price:    float
    target_price:  float
    max_hold_days: int
    pred_ret_pct:  float = 0.0
    prob_up:       float = 0.5
    regime:        str   = "UNKNOWN"


@dataclass
class Order:
    """Virtual order created from a Signal."""
    order_id:      str
    signal_date:   date
    stock:         str
    direction:     str
    quantity:      int
    entry_price:   float
    stop_price:    float
    target_price:  float
    max_hold_days: int
    status:        OrderStatus         = OrderStatus.PENDING
    fill_price:    Optional[float]     = None
    fill_date:     Optional[date]      = None


@dataclass
class Position:
    """An open or closed position."""
    position_id:   str
    order_id:      str
    stock:         str
    direction:     str
    quantity:      int
    entry_price:   float
    entry_date:    date
    stop_price:    float
    target_price:  float
    max_hold_days: int
    status:        PositionStatus      = PositionStatus.OPEN
    exit_price:    Optional[float]     = None
    exit_date:     Optional[date]      = None
    exit_reason:   Optional[ExitReason]= None
    realized_pnl:  float               = 0.0
    days_held:     int                 = 0

"""
Paper-trading environment backed by yfinance OHLCV data.

Each episode walks a fixed window of daily bars for one symbol. The agent
chooses buy / sell / hold; rewards are continuous step returns on portfolio
value (not binary pass/fail).
"""

from __future__ import annotations

import math
import random
from typing import Any

from bench_common.env_sdk.base import BaseEnv, StepResult

DEFAULT_SYMBOL = "SPY"
DEFAULT_WINDOW = 30
INITIAL_CASH = 10_000.0
TRADE_FRACTION = 0.25  # fraction of cash (buy) or shares (sell) per action


def _fetch_bars(symbol: str, *, window: int, seed: int | None) -> list[dict[str, float]]:
    """Load recent daily OHLCV bars; fall back to synthetic data when offline."""
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="6mo", interval="1d", auto_adjust=True)
        if hist is not None and len(hist) >= window + 5:
            rows = hist.tail(window + 20).reset_index()
            bars: list[dict[str, float]] = []
            for _, row in rows.iterrows():
                bars.append(
                    {
                        "open": float(row["Open"]),
                        "high": float(row["High"]),
                        "low": float(row["Low"]),
                        "close": float(row["Close"]),
                        "volume": float(row["Volume"]),
                    }
                )
            rng = random.Random(seed)
            start = rng.randint(0, max(0, len(bars) - window - 1))
            return bars[start : start + window]
    except Exception:
        pass

    rng = random.Random(seed)
    price = 400.0 + rng.random() * 50.0
    bars = []
    for _ in range(window):
        drift = rng.uniform(-0.015, 0.015)
        open_p = price
        close_p = max(1.0, price * (1.0 + drift))
        high_p = max(open_p, close_p) * (1.0 + rng.uniform(0, 0.005))
        low_p = min(open_p, close_p) * (1.0 - rng.uniform(0, 0.005))
        bars.append(
            {
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": float(rng.randint(1_000_000, 50_000_000)),
            }
        )
        price = close_p
    return bars


def _normalize_action(action: Any) -> str:
    raw = str(action).strip().lower().strip("\"'")
    aliases = {
        "b": "buy",
        "s": "sell",
        "h": "hold",
        "long": "buy",
        "flat": "sell",
        "wait": "hold",
    }
    return aliases.get(raw, raw)


class TradingEnv(BaseEnv):
    def __init__(self) -> None:
        self._symbol = DEFAULT_SYMBOL
        self._window = DEFAULT_WINDOW
        self._bars: list[dict[str, float]] = []
        self._step_idx = 0
        self._cash = INITIAL_CASH
        self._shares = 0.0
        self._initial_value = INITIAL_CASH
        self._prev_value = INITIAL_CASH

    def reset(self, seed: int | None = None, **params: Any) -> dict[str, Any]:
        symbol = str(params.get("symbol", DEFAULT_SYMBOL)).upper()
        window = int(params.get("window", DEFAULT_WINDOW))
        if window < 5:
            window = 5

        self._symbol = symbol
        self._window = window
        self._bars = _fetch_bars(symbol, window=window, seed=seed)
        self._step_idx = 0
        self._cash = INITIAL_CASH
        self._shares = 0.0
        self._initial_value = INITIAL_CASH
        self._prev_value = INITIAL_CASH
        return self._obs()

    def _price(self) -> float:
        idx = min(self._step_idx, len(self._bars) - 1)
        return float(self._bars[idx]["close"])

    def _portfolio_value(self) -> float:
        return self._cash + self._shares * self._price()

    def _obs(self) -> dict[str, Any]:
        bar = self._bars[self._step_idx]
        value = self._portfolio_value()
        prev_close = float(self._bars[self._step_idx - 1]["close"]) if self._step_idx else bar["close"]
        daily_return = (bar["close"] - prev_close) / prev_close if self._step_idx else 0.0
        return {
            "symbol": self._symbol,
            "step": self._step_idx,
            "max_steps": len(self._bars) - 1,
            "bar": {
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
                "volume": bar["volume"],
                "daily_return": round(daily_return, 6),
            },
            "position": {
                "cash": round(self._cash, 2),
                "shares": round(self._shares, 4),
                "portfolio_value": round(value, 2),
            },
            "message": (
                f"Paper trade {self._symbol}. Actions: buy, sell, hold. "
                f"Maximize portfolio return over {len(self._bars) - 1} trading days."
            ),
        }

    def parse_action(self, action: Any) -> str:
        return _normalize_action(action)

    def step(self, action: Any) -> StepResult:
        if not self._bars:
            raise RuntimeError("Call reset() before step()")

        act = _normalize_action(action)
        price = self._price()

        if act == "buy" and self._cash > 0:
            budget = self._cash * TRADE_FRACTION
            shares = budget / price
            self._shares += shares
            self._cash -= budget
        elif act == "sell" and self._shares > 0:
            sell_shares = self._shares * TRADE_FRACTION
            self._cash += sell_shares * price
            self._shares -= sell_shares

        value_before = self._prev_value
        self._step_idx += 1
        at_end = self._step_idx >= len(self._bars) - 1
        value_after = self._portfolio_value()
        self._prev_value = value_after

        # Continuous step reward: log return on portfolio (0 when flat and prices unchanged)
        if value_before > 0 and value_after > 0:
            reward = math.log(value_after / value_before)
        else:
            reward = 0.0

        total_return = (value_after - self._initial_value) / self._initial_value
        info = {
            "action": act,
            "portfolio_value": str(round(value_after, 4)),
            "total_return": str(round(total_return, 6)),
            "step_log_return": str(round(reward, 6)),
        }

        return StepResult(
            observation=self._obs(),
            reward=reward,
            terminated=at_end,
            truncated=False,
            info=info,
        )

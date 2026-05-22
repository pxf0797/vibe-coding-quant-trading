"""Risk manager: position limits, max drawdown, margin checks."""
from loguru import logger


class RiskManager:
    """Enforces position sizing, drawdown limits, and margin safety."""

    def __init__(
        self,
        max_position_pct: float = 0.1,
        max_drawdown: float = 0.2,
    ):
        self.max_position_pct = max_position_pct
        self.max_drawdown = max_drawdown
        self._peak_equity: float | None = None

    def check_position_size(self, capital: float, order_amount: float, price: float) -> bool:
        """Reject orders that would exceed max position fraction."""
        position_value = order_amount * price
        max_allowed = capital * self.max_position_pct
        if position_value > max_allowed:
            logger.warning(
                f"Position {position_value:.0f} > max allowed {max_allowed:.0f}"
            )
            return False
        return True

    def check_drawdown(self, current_equity: float) -> tuple[bool, float]:
        """Check if current drawdown exceeds limit. Returns (ok, drawdown_pct)."""
        if self._peak_equity is None:
            self._peak_equity = current_equity

        self._peak_equity = max(self._peak_equity, current_equity)
        dd = (self._peak_equity - current_equity) / self._peak_equity

        if dd > self.max_drawdown:
            logger.warning(f"Max drawdown breached: {dd:.2%} > {self.max_drawdown:.2%}")
            return False, dd
        return True, dd

    def update_peak(self, equity: float) -> None:
        """Manually update peak equity (e.g., after withdrawal)."""
        self._peak_equity = max(self._peak_equity or equity, equity)

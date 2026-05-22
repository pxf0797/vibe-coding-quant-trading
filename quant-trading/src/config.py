"""Configuration loader: reads default.toml into typed dataclass objects."""
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # Python < 3.11 fallback

DEFAULT_PATH = Path(__file__).parent.parent / "config" / "default.toml"


@dataclass
class ExitConfig:
    min_profit_threshold: float
    dynamic_gravity_alpha: float
    no_recalc_threshold: float
    half_life_minutes: float
    emergency_divergence: float
    timeout_hours: float
    tick_size: float
    step_size: float


@dataclass
class ExchangeConfig:
    name: str
    testnet: bool


@dataclass
class RiskConfig:
    max_position_pct: float
    max_drawdown: float


@dataclass
class Config:
    exchange: ExchangeConfig
    exit: ExitConfig
    risk: RiskConfig


def load_config(path: Path | None = None) -> Config:
    """Load TOML config and return typed Config object."""
    p = path or DEFAULT_PATH
    with open(p, "rb") as f:
        raw = tomllib.load(f)

    return Config(
        exchange=ExchangeConfig(**raw["exchange"]),
        exit=ExitConfig(**raw["exit"]),
        risk=RiskConfig(**raw["risk"]),
    )

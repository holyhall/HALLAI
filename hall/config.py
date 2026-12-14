from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Train(Strict):
    dataset: str = Field(pattern=r"^[a-z0-9-]{1,81}$")
    companion: str | None = Field(None, pattern=r"^[a-z0-9-]{1,81}$")
    max_age_s: int = Field(0, ge=0, le=300)
    model: Literal[
        "Zero", "Ridge", "LightGBM", "HALL-TCN", "HALL-GRU", "HALL-Transformer"
    ] = "Ridge"
    horizons: list[Literal[5, 15, 30, 60, 300, 900]] = Field(
        default_factory=lambda: [60, 300], min_length=1, max_length=6
    )
    window: int = Field(32, ge=8, le=256)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    epochs: int = Field(4, ge=1, le=500)
    batch: int = Field(64, ge=4, le=512)
    width: Literal[32, 64, 96, 128] = 64
    lr: float = Field(0.001, ge=0.00001, le=0.02)
    patience: int = Field(5, ge=1, le=50)
    alpha: float = Field(10, ge=0.001, le=10000)
    device: Literal["cpu", "cuda", "auto"] = "auto"
    max_seconds: int = Field(600, ge=10, le=28800)
    fold: int = Field(0, ge=0, le=2)

    @model_validator(mode="after")
    def unique_horizons(self):
        if self.horizons != sorted(set(self.horizons)):
            raise ValueError("Горизонты должны идти по возрастанию без повторов")
        return self


class Archive(Strict):
    symbol: Literal["BTCUSDT", "ETHUSDT"] = "BTCUSDT"
    day: str = Field("2024-06-01", pattern=r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}$")
    step: Literal[1, 60, 300] = 60
    end_day: str | None = Field(None, pattern=r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}$")


class Collector(Strict):
    symbol: Literal["BTCUSDT", "ETHUSDT"] = "BTCUSDT"
    seconds: int = Field(45, ge=10, le=3600)


class Scenario(Strict):
    run: str = Field(pattern=r"^[a-z0-9-]{1,81}$")
    horizon: Literal[5, 15, 30, 60, 300, 900, 1800, 3600] = 300
    balance: float = Field(10000, gt=0, le=1e10)
    collateral: float = Field(100, gt=0, le=1e8)
    leverage: float = Field(1, ge=1, le=20)
    fee_bps: float = Field(4, ge=0, le=100)
    spread_bps: float = Field(2, ge=0, le=100)
    slippage_bps: float = Field(0, ge=0, le=100)
    max_exposure: float | None = Field(None, gt=0, le=1e10)
    max_drawdown: float | None = Field(None, gt=0, le=1)
    max_loss: float | None = Field(None, gt=0, le=1e10)
    funding_bps_day: float = Field(0, ge=-100, le=100)
    gas_quote: float = Field(0.01, ge=0, le=1000)
    # When provided, native gas replaces the quote-denominated network cost.
    gas_ton: float | None = Field(None, ge=0, le=1000)
    ton_quote_rate: float | None = Field(None, gt=0, le=100000)
    inference_ms: float = Field(0, ge=0, le=60000)
    borrow_bps_day: float = Field(0, ge=0, le=100)

    @model_validator(mode="after")
    def native_conversion(self):
        if (self.gas_ton is None) != (self.ton_quote_rate is None):
            raise ValueError(
                "Для gas в TON нужны и сумма TON, и сценарный курс котировки"
            )
        return self

    delay_s: int = Field(1, ge=1, le=300)
    threshold_bps: float = Field(1, ge=0, le=1000)


class Search(Strict):
    dataset: str = Field(pattern=r"^[a-z0-9-]{1,81}$")
    cutoff: int = Field(ge=946684800)
    window: int = Field(32, ge=8, le=256)
    horizon: int = Field(5, ge=1, le=300)
    k: int = Field(5, ge=1, le=30)

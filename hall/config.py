from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)


class Train(Strict):
    dataset: str=Field(pattern=r"^[a-z0-9-]{1,81}$")
    model: Literal["Zero","Ridge","LightGBM","HALL-TCN","HALL-GRU","HALL-Transformer"]="Ridge"
    horizons: list[Literal[5,15,30,60,300,900]]=Field(default_factory=lambda:[60,300],min_length=1,max_length=6)
    window: int=Field(32,ge=8,le=256)
    seed: int=Field(42,ge=0,le=2**31-1)
    epochs: int=Field(4,ge=1,le=500)
    batch: int=Field(64,ge=4,le=512)
    width: Literal[32,64,96,128]=64
    lr: float=Field(.001,ge=.00001,le=.02)
    patience: int=Field(5,ge=1,le=50)
    device: Literal["cpu","cuda","auto"]="auto"
    max_seconds: int=Field(600,ge=10,le=28800)
    fold: int=Field(0,ge=0,le=2)

    @model_validator(mode="after")
    def unique_horizons(self):
        if self.horizons!=sorted(set(self.horizons)):
            raise ValueError("Горизонты должны идти по возрастанию без повторов")
        return self


class Archive(Strict):
    symbol: Literal["BTCUSDT","ETHUSDT"]="BTCUSDT"
    day: str=Field("2024-06-01",pattern=r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}$")
    step: Literal[1,60,300]=60


class Collector(Strict):
    symbol: Literal["BTCUSDT","ETHUSDT"]="BTCUSDT"
    seconds: int=Field(45,ge=10,le=3600)


class Scenario(Strict):
    run: str=Field(pattern=r"^[a-z0-9-]{1,81}$")
    horizon: Literal[5,15,30,60,300,900]=300
    balance: float=Field(10000,gt=0,le=1e10)
    collateral: float=Field(100,gt=0,le=1e8)
    leverage: float=Field(1,ge=1,le=20)
    fee_bps: float=Field(4,ge=0,le=100)
    spread_bps: float=Field(2,ge=0,le=100)
    funding_bps_day: float=Field(0,ge=-100,le=100)
    gas_quote: float=Field(.01,ge=0,le=1000)
    delay_s: int=Field(1,ge=1,le=300)
    threshold_bps: float=Field(1,ge=0,le=1000)


class Search(Strict):
    dataset: str=Field(pattern=r"^[a-z0-9-]{1,81}$")
    cutoff: int=Field(ge=946684800)
    window: int=Field(32,ge=8,le=256)
    horizon: int=Field(5,ge=1,le=300)
    k: int=Field(5,ge=1,le=30)


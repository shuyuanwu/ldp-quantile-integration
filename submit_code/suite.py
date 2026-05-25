"""Dataclasses describing experiments, suites, and methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Tuple

from scipy.stats import norm


BiasStrategy = Callable[[int], Sequence[Sequence[float]]]
NORMAL_975_QUANTILE = float(norm.ppf(0.975))


@dataclass(frozen=True)
class LearningRateConfig:
    c0: float = 1.0
    a: float = 0.6
    b0: float = 0.0


@dataclass(frozen=True)
class MethodSpec:
    name: str
    strategy: str
    z_score: float = NORMAL_975_QUANTILE
    lambda_value: float | None = None
    select_lambda: bool = False


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    mechanism: str = "rr"
    lr: LearningRateConfig = LearningRateConfig()
    burn_in_ratio: float = 0.0
    lambda_grid: Tuple[float, ...] = (1.0,)
    methods: Tuple[MethodSpec, ...] = ()


@dataclass
class ScenarioSpec:
    name: str
    description: str
    n_sites: int
    n_sim: int
    dist_type: str
    taus: Tuple[float, ...]
    target_sample_sizes: Tuple[int, ...]
    source_props: Tuple[float, ...]
    bias_strategy: BiasStrategy
    rs_options: Tuple[Tuple[float, ...], ...]
    chain_lookup: Mapping[int, int]
    suites: Tuple[SuiteSpec, ...]
    output_name: str
    row_fields: Tuple[str, ...] = ("bias_id",)
    base_seed: int = 2022
    target_seed: int | None = None

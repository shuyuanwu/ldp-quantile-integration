"""Scenario registry mirroring the legacy submit experiments."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .biases import continuous_biases, monotone_biases
from .suite import MethodSpec, ScenarioSpec, SuiteSpec

DEFAULT_CHAIN_MAP = {20000: 8, 100000: 10, 200000: 20}
DEFAULT_LAMBDA_GRID = tuple(np.insert(np.logspace(-4, 1, 6), -1, 3.0))

OPT_METHOD = MethodSpec(name="opt", strategy="opt", select_lambda=True)
INV_METHOD = MethodSpec(name="inv", strategy="opt", lambda_value=0.0)
MSE_METHOD = MethodSpec(name="mse", strategy="opt", lambda_value=1.0)
CONS_METHOD = MethodSpec(name="cons", strategy="cons", lambda_value=1.0)
TGT_METHOD = MethodSpec(name="tgt", strategy="target", z_score=6.74735)
DPSGD_METHOD = MethodSpec(name="dpsgd", strategy="opt", lambda_value=1.0)


def _monotone_strategy(step_small_factor: float, step_big_factor: float, n_sites: int):
    def _strategy(n_samples: int):
        scale = 1 / np.sqrt(n_samples)
        return monotone_biases(step_small_factor * scale, step_big_factor * scale, n_sites)

    return _strategy


def _gbias_bias_strategy(n_sites: int, num_points: int = 11):
    """Use different continuous ranges depending on the target sample size."""
    start_small = -5.0  # corresponds to exp(-5)
    end_small = 1.0
    start_large = -5.0 - float(np.log(4.0))  # corresponds to exp(-5) / 4
    end_large = 0.25

    def _strategy(n_samples: int):
        if n_samples >= 200000:
            return continuous_biases(end_large, num_points, n_sites, start_exp=start_large)
        return continuous_biases(end_small, num_points, n_sites, start_exp=start_small)

    return _strategy


def _constant_rs(n_sites: int, value: float = 0.5) -> Tuple[Tuple[float, ...], ...]:
    return (tuple([value] * n_sites),)


def _dpsgd_suite(lambda_grid=DEFAULT_LAMBDA_GRID) -> SuiteSpec:
    return SuiteSpec(
        name="dpsgd",
        mechanism="laplace",
        lambda_grid=lambda_grid,
        methods=(DPSGD_METHOD,),
    )


SCENARIOS: Dict[str, ScenarioSpec] = {
    "case_bias": ScenarioSpec(
        name="case_bias",
        description="Discrete bias grid with heterogeneous offsets.",
        n_sites=4,
        n_sim=1000,
        dist_type="normal",
        taus=(0.25,),
        target_sample_sizes=(20000, 200000),
        source_props=(3.0,),
        bias_strategy=_monotone_strategy(0.1, 100.0, 4),
        rs_options=_constant_rs(4, 0.5),
        chain_lookup=DEFAULT_CHAIN_MAP,
        suites=(
            SuiteSpec(
                name="transfer",
                lambda_grid=DEFAULT_LAMBDA_GRID,
                methods=(OPT_METHOD, INV_METHOD, MSE_METHOD),
            ),
            _dpsgd_suite(),
        ),
        output_name="case_bias.csv",
        row_fields=("bias_id",),
        base_seed=2022,
    ),
    "case_bias_target": ScenarioSpec(
        name="case_bias_target",
        description="Target-site focus under discrete biases.",
        n_sites=4,
        n_sim=1000,
        dist_type="normal",
        taus=(0.25,),
        target_sample_sizes=(20000, 200000),
        source_props=(3.0,),
        bias_strategy=_monotone_strategy(0.1, 100.0, 4),
        rs_options=_constant_rs(4, 0.5),
        chain_lookup=DEFAULT_CHAIN_MAP,
        suites=(SuiteSpec(name="target", methods=(TGT_METHOD,)),),
        output_name="case_bias_target.csv",
        row_fields=("bias_id",),
        base_seed=2022,
        target_seed=511,
    ),
    "case_gbias": ScenarioSpec(
        name="case_gbias",
        description="Continuous bias grid for heterogeneous sites.",
        n_sites=4,
        n_sim=1000,
        dist_type="normal",
        taus=(0.25, 0.5),
        target_sample_sizes=(20000, 200000),
        source_props=(3.0,),
        bias_strategy=_gbias_bias_strategy(4),
        rs_options=_constant_rs(4, 0.5),
        chain_lookup=DEFAULT_CHAIN_MAP,
        suites=(
            SuiteSpec(
                name="transfer",
                lambda_grid=DEFAULT_LAMBDA_GRID,
                methods=(OPT_METHOD, MSE_METHOD, CONS_METHOD, TGT_METHOD),
            ),
        ),
        output_name="gbias.csv",
        row_fields=("bias_id",),
        base_seed=2022,
    ),
}

"""TransferDPQuantile implementation built on the multi-chain estimator."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .multi_chain import MultiChainDPQuantile
from .weights import (
    NORMAL_975_QUANTILE,
    compute_conservative_weights,
    compute_optimal_weights,
)


class TransferDPQuantile:
    """Fit one multi-chain estimator per site and aggregate with custom weights."""

    def __init__(
        self,
        K_list: Sequence[int],
        rs: Sequence[float],
        tau: float,
        mechanism: str = "rr",
        burn_in_ratio: float = 0.0,
        c0: float = 1.0,
        a: float = 0.6,
        b0: float = 0.0,
        true_q: float | None = None,
    ) -> None:
        if len(K_list) != len(rs):
            raise ValueError("K_list and rs must have the same length.")
        self.K_list = list(int(k) for k in K_list)
        self.rs = list(float(r) for r in rs)
        self.tau = tau
        self.mechanism = mechanism
        self.burn_in_ratio = burn_in_ratio
        self.c0 = c0
        self.a = a
        self.b0 = b0
        self.true_q = true_q
        self.estimators = [
            MultiChainDPQuantile(
                K=k,
                tau=self.tau,
                r=r,
                mechanism=self.mechanism,
                burn_in_ratio=self.burn_in_ratio,
                c0=self.c0,
                a=self.a,
                b0=self.b0,
                true_q=self.true_q,
            )
            for k, r in zip(self.K_list, self.rs)
        ]
        self.global_means: list[float] = []
        self.global_vars: list[float] = []
        self.global_biases: list[float] = []

    def fit(self, datas: Sequence[Sequence[float]]) -> "TransferDPQuantile":
        if len(datas) != len(self.estimators):
            raise ValueError("datas must match the number of sites.")
        self.global_means.clear()
        self.global_vars.clear()
        for estimator, stream in zip(self.estimators, datas):
            estimator.fit(stream)
            self.global_means.append(estimator.global_mean)
            self.global_vars.append(estimator.global_var)
        target_mean = self.global_means[0]
        self.global_biases = [mean - target_mean for mean in self.global_means]
        return self

    def _delta_variance(self, weights: Sequence[float], lambd: float, strategy: str) -> float:
        weights_arr = np.asarray(weights, dtype=float)
        biases = np.asarray(self.global_biases, dtype=float)
        variances = np.asarray(self.global_vars, dtype=float)
        lambd = float(lambd)

        if strategy == "cons":
            adj_bias = biases.copy()
            if len(adj_bias) > 1:
                se = np.sqrt(np.maximum(variances[1:] + variances[0], 0.0))
                adj_bias[1:] = np.abs(biases[1:]) + NORMAL_975_QUANTILE * se
            denom = np.clip(variances + lambd * adj_bias**2, 1e-12, None)
            h = np.zeros_like(weights_arr)
            h[1:] = -2.0 * lambd * adj_bias[1:] * np.sign(biases[1:]) / denom[1:]
        else:
            denom = np.clip(variances + lambd * biases**2, 1e-12, None)
            h = np.zeros_like(weights_arr)
            h[1:] = -2.0 * lambd * biases[1:] / denom[1:]

        mean_bias = float(np.dot(weights_arr, biases))
        gradients = np.zeros_like(weights_arr)
        for k in range(1, len(weights_arr)):
            gradients[k] = weights_arr[k] + h[k] * weights_arr[k] * (biases[k] - mean_bias)
        gradients[0] = 1.0 - float(np.sum(gradients[1:]))
        return float(np.dot(gradients**2, variances))

    def aggregate(self, lambd: float, strategy: str = "opt"):
        if not self.global_means:
            raise RuntimeError("Call fit() before aggregate().")
        strategy = strategy.lower()
        if strategy == "opt":
            weights = compute_optimal_weights(self.global_biases, self.global_vars, lambd)
        elif strategy == "cons":
            weights = compute_conservative_weights(self.global_biases, self.global_vars, lambd)
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")
        estimate = float(np.dot(weights, self.global_means))
        variance = self._delta_variance(weights, lambd, strategy)
        return weights, estimate, variance

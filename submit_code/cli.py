"""Command-line interface for running different scenarios."""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Sequence

from .runner import run_scenario
from .scenarios import SCENARIOS


def _format_numeric(value: float) -> str:
    text = f"{value:.6g}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _replace_r(rs_vec: Sequence[float], new_r: float) -> tuple[float, ...]:
    if not rs_vec:
        return tuple()
    return tuple(new_r for _ in rs_vec)


def _output_name_with_suffix(
    case_name: str,
    dist_type: str,
    taus: Sequence[float],
    tau_values: Sequence[float] | None = None,
    r_value: float | None = None,
) -> str:
    tau_iter = tau_values or taus or ()
    if not isinstance(tau_iter, (list, tuple)):
        tau_iter = (tau_iter,)
    tau_suffix = "_".join(_format_numeric(t) for t in tau_iter)
    name = f"{case_name}_{dist_type}_tau{tau_suffix}"
    if r_value is not None:
        name += f"_r{_format_numeric(r_value)}"
    return f"{name}.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List available scenarios.")
    list_parser.add_argument("--verbose", action="store_true", help="Show descriptions.")

    run_parser = subparsers.add_parser("run", help="Execute one or more scenarios.")
    run_parser.add_argument("cases", nargs="+", choices=sorted(SCENARIOS.keys()))
    run_parser.add_argument(
        "--output-dir", default="output", help="Directory to store CSV files."
    )
    run_parser.add_argument(
        "--opt-lambda-scale",
        type=float,
        default=8.0,
        help="Scaling constant c in λ = c·log(N)/sqrt(N) for the opt method.",
    )
    run_parser.add_argument(
        "--simulations",
        type=int,
        default=None,
        help="Override the default number of Monte-Carlo replications.",
    )
    run_parser.add_argument(
        "--only",
        help="Run only the suite/method whose name matches this value (e.g., dpsgd).",
    )
    run_parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Limit aggregation to these method names (e.g., opt mse).",
    )
    run_parser.add_argument(
        "--r",
        type=float,
        help="Override source-site randomized-response rate for constant-r scenarios.",
    )
    run_parser.add_argument(
        "--dist-type",
        help="Override the scenario distribution type (e.g., normal, laplace).",
    )
    run_parser.add_argument(
        "--tau",
        type=float,
        help="Override the scenario tau with a single value.",
    )
    run_parser.add_argument("--ray-address", default=None, help="Optional Ray cluster address.")

    args = parser.parse_args()
    if args.command == "list":
        for name, spec in SCENARIOS.items():
            if args.verbose:
                print(f"{name:20s} - {spec.description}")
            else:
                print(name)
        return

    if args.command == "run":
        for case in args.cases:
            spec = SCENARIOS[case]
            if args.dist_type:
                spec = replace(spec, dist_type=args.dist_type)
            if args.tau is not None:
                spec = replace(spec, taus=(args.tau,))
            if args.r is not None and spec.rs_options:
                rs_override = tuple((_replace_r(vec, args.r)) for vec in spec.rs_options)
                spec = replace(spec, rs_options=rs_override)
            output_name = _output_name_with_suffix(
                case,
                spec.dist_type,
                spec.taus,
                tau_values=args.tau if case == "case_gbias" else None,
                r_value=args.r,
            )
            path = run_scenario(
                spec,
                output_dir=args.output_dir,
                ray_address=args.ray_address,
                opt_lambda_scale=args.opt_lambda_scale,
                suite_filter=args.only,
                n_sim_override=args.simulations,
                method_filter=args.methods,
                output_name=output_name,
            )
            print(f"{case} completed → {path}")
        return


if __name__ == "__main__":
    main()

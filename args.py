"""Command-line options; OpenFGL reads its own options from the same command line."""

import argparse

from src.params.experiment_params import DATASETS


def args_parser() -> argparse.Namespace:
    """Parse this project's options and leave the rest to ``openfgl.config``."""
    parser = argparse.ArgumentParser(
        description="Structure-aware FedALA experiments on OpenFGL"
    )
    parser.add_argument(
        "--experiment",
        choices=["structure_aware", "reproduce", "log_plots"],
        default="structure_aware",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument(
        "--log_file",
        default="benchmark_log.out",
        help="Raw benchmark log read by --experiment log_plots.",
    )
    args, _ = parser.parse_known_args()
    return args

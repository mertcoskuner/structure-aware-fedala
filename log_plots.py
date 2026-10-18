"""Runner: convergence, generalization and fairness figures from a raw benchmark log."""

import os

from src.utils.plot_helper import generate_graphs, parse_full_log


def run_log_plots(cli) -> None:
    """Parse ``--log_file`` and write the per-dataset figures."""
    os.makedirs("plots", exist_ok=True)
    log_filename = cli.log_file
    df_round, df_client = parse_full_log(log_filename)
    if df_round is not None:
        generate_graphs(df_round, df_client)

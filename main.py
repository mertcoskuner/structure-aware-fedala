"""Entry point: FedALA-SA benchmark, FedALA reproduction or figures from a log."""

from args import args_parser
from log_plots import run_log_plots
from reproduce import run_reproduction
from structure_aware import run_structure_aware

RUNNERS = {
    "structure_aware": run_structure_aware,
    "reproduce": run_reproduction,
    "log_plots": run_log_plots,
}


def main() -> None:
    """Run the selected experiment."""
    cli = args_parser()
    RUNNERS[cli.experiment](cli)


if __name__ == "__main__":
    main()

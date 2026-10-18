"""Runner: vanilla FedALA reproduction across the benchmark datasets."""

from functools import partial
from multiprocessing import Manager

import pandas as pd

import openfgl.config as config
from src.params.experiment_params import NUM_TRIALS, REPRODUCTION_ALGORITHMS
from src.utils.experiment_helper import run_algorithm


def run_reproduction(cli) -> None:
    """Run FedALA on every dataset and write ``fedala_reproduction_results.csv``."""
    args = config.args
    args.root = "./data"
    args.simulation_mode = "subgraph_fl_metis"
    args.num_clients = 10
    args.model = ["gcn"]
    args.metrics = ["accuracy"]

    args.num_rounds = 100
    args.local_epochs = 3
    args.learning_rate = 0.01
    args.batch_size = 128
    args.weight_decay = 5e-4
    args.dropout = 0.5
    args.optimizer = "adam"
    args.task = "node_cls"

    if not hasattr(args, "ala_init"):
        args.ala_init = 0.5
    if not hasattr(args, "ala_lr"):
        args.ala_lr = 1e-2

    target_datasets = cli.datasets
    target_algorithms = REPRODUCTION_ALGORITHMS
    num_trials = NUM_TRIALS
    print("=" * 70)
    print("FEDALA REPRODUCTION BENCHMARK")
    print("=" * 70)

    tasks = []
    for algo_name in target_algorithms:
        for dataset_name in target_datasets:
            tasks.append((algo_name, dataset_name))

    full_results = {
        algo: {ds: "N/A" for ds in target_datasets} for algo in target_algorithms
    }

    manager = Manager()
    progress_dict = manager.dict()

    worker_func = partial(
        run_algorithm,
        args_template=args,
        num_trials=num_trials,
        progress_dict=progress_dict,
    )

    print("Starting execution...\n")

    results = []
    for task in tasks:
        print(f"Running {task[0]} on {task[1]}...")
        res = worker_func(*task)
        results.append(res)
        print(f"Result: {res[2]}")

    for algo_name, dataset_name, result_str in results:
        full_results[algo_name][dataset_name] = result_str

    df = pd.DataFrame.from_dict(full_results, orient="index")
    df.to_csv("fedala_reproduction_results.csv")
    print(df)

    print("\n" + "=" * 70)
    print("COMPLETED! Results saved to 'fedala_reproduction_results.csv'.")
    print("=" * 70)

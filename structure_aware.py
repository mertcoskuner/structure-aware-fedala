"""Runner: the FedALA-SA benchmark and its figures."""

import os

import pandas as pd

import openfgl.config as config
from src.params.experiment_params import NUM_TRIALS, SCENARIOS
from src.utils.experiment_helper import run_scenario
from src.utils.plot_helper import (
    generate_plots,
    plot_full_scalability,
    plot_learning_curve,
)


def run_structure_aware(cli) -> None:
    """Run every scenario on every dataset; write the results CSV and the figures."""
    os.makedirs("plots", exist_ok=True)
    args = config.args
    args.root = "./data"
    args.simulation_mode = "subgraph_fl_metis"
    args.model = ["gcn"]
    args.metrics = ["accuracy"]

    args.num_rounds = 50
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
    num_trials = NUM_TRIALS
    scenarios = SCENARIOS
    print("=" * 80)
    print("FEDALA-SA FINAL BENCHMARK + PLOTTING (With Convergence Curves)")
    print("=" * 80)

    all_results = []

    convergence_data = {ds: {} for ds in target_datasets}

    for dataset_name in target_datasets:
        print(f"\nProcessing Dataset: {dataset_name}...")

        for scenario in scenarios:
            res = run_scenario(scenario, dataset_name, args, num_trials)

            if res:
                all_results.append(res)

                if res["Clients"] == 10:
                    history = res.get("Acc History", [])

                    if history and isinstance(history, list) and len(history) > 0:
                        convergence_data[dataset_name][res["Method"]] = history

    if all_results:
        df = pd.DataFrame(all_results)

        df_clean = df.drop(columns=["Acc History"], errors="ignore")
        csv_filename = "fedala_sa_final_results.csv"
        df_clean.to_csv(csv_filename, index=False)

        print("\n" + "=" * 80)
        print(f"BENCHMARK COMPLETED. Results saved to {csv_filename}")

        print(df_clean[["Method", "Dataset", "Clients", "Result (Mean±Std)"]])

        print("\n--- Generating Summary Plots ---")
        generate_plots(df)
        plot_full_scalability()

        print("\n--- Generating Convergence Plots (Per Dataset) ---")
        for dataset_name, method_histories in convergence_data.items():
            if method_histories:
                plot_learning_curve(dataset_name, method_histories)

        print("=" * 80)
    else:
        print("\nNo results obtained.")

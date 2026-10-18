"""Ablation, convergence, scalability and fairness figures, written under ``plots/``."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.switch_backend("Agg")


def generate_plots(df):
    """Bar chart of the 10-client ablation (baseline, proximal, privacy)."""
    print("\n" + "=" * 80)
    print("GENERATING SUMMARY PLOTS...")

    sns.set(style="whitegrid")
    plt.rcParams.update({"font.size": 12})

    try:
        df_10 = df[df["Clients"] == 10].copy()
        desired_order = [
            "Baseline (Vanilla FedALA)",
            "FedALA-SA (Opt 2 - Proximal)",
            "FedALA-SA + Privacy",
        ]
        plot_order = [m for m in desired_order if m in df_10["Method"].unique()]

        plt.figure(figsize=(10, 6))
        bars = sns.barplot(
            data=df_10,
            x="Method",
            y="Mean Acc",
            order=plot_order,
            palette="viridis",
            capsize=0.1,
        )
        plt.ylim(min(df_10["Mean Acc"]) - 5, max(df_10["Mean Acc"]) + 5)
        plt.title(
            "Ablation Study: Impact of Structure Awareness & Privacy",
            fontsize=14,
            fontweight="bold",
        )
        plt.ylabel("Test Accuracy (%)")
        plt.xlabel("")
        plt.xticks(rotation=10)

        for p in bars.patches:
            height = p.get_height()
            if height > 0:
                plt.text(
                    p.get_x() + p.get_width() / 2.0,
                    height + 0.5,
                    f"{height:.2f}%",
                    ha="center",
                    fontweight="bold",
                )

        plt.tight_layout()
        plt.savefig("plots/fedala_sa_ablation_study.png", dpi=300)
        print(">> Saved: fedala_sa_ablation_study.png")
        plt.close()
    except Exception as e:
        print(f"Error plotting Ablation: {e}")


def plot_learning_curve(dataset_name, history_dict):
    """Plot test accuracy against communication rounds for one dataset."""
    if not history_dict:
        return

    print(f"   > Plotting Convergence for {dataset_name}...")
    plt.figure(figsize=(10, 7))
    sns.set_theme(style="whitegrid")

    palette = sns.color_palette("tab10", n_colors=len(history_dict))

    for i, (method_name, acc_list) in enumerate(history_dict.items()):
        if not acc_list or len(acc_list) < 2:
            continue

        rounds = range(1, len(acc_list) + 1)
        sns.lineplot(
            x=rounds, y=acc_list, label=method_name, linewidth=2.5, color=palette[i]
        )

    plt.title(
        f"Convergence ({dataset_name}): Accuracy vs. Rounds",
        fontsize=15,
        fontweight="bold",
    )
    plt.ylabel("Test Accuracy (%)", fontweight="bold")
    plt.xlabel("Communication Rounds", fontweight="bold")
    plt.legend(title="Method", loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    filename = f"plots/fedala_sa_convergence_{dataset_name}.png"
    plt.savefig(filename, dpi=300)
    print(f"     Saved: {filename}")
    plt.close()


def plot_full_scalability():
    """Accuracy against client count for every method, from the results CSV."""
    csv_path = "fedala_sa_final_results.csv"
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        return

    sns.set_theme(style="whitegrid")

    def clean_name(row):
        name = row["Method"]
        if "Baseline" in name:
            return "Baseline"
        if "Opt 1" in name:
            return "Opt 1 (Degree)"
        if "Opt 2" in name and "Privacy" not in name:
            return "Opt 2 (Proximal)"
        if "Opt 3" in name:
            return "Opt 3 (Layers)"
        if "Privacy" in name:
            return "Opt 2 + Privacy"
        return name

    df["ShortName"] = df.apply(clean_name, axis=1)

    try:
        plt.figure(figsize=(10, 7))
        hue_order = [
            "Baseline",
            "Opt 1 (Degree)",
            "Opt 3 (Layers)",
            "Opt 2 (Proximal)",
            "Opt 2 + Privacy",
        ]
        palette = {
            "Baseline": "gray",
            "Opt 1 (Degree)": "cornflowerblue",
            "Opt 3 (Layers)": "teal",
            "Opt 2 (Proximal)": "darkorange",
            "Opt 2 + Privacy": "purple",
        }

        sns.lineplot(
            data=df,
            x="Clients",
            y="Mean Acc",
            hue="ShortName",
            style="ShortName",
            palette=palette,
            hue_order=hue_order,
            markers=True,
            markersize=12,
            linewidth=3,
        )
        plt.title("Full Scalability Analysis", fontsize=15, fontweight="bold")
        plt.ylabel("Test Accuracy (%)")
        plt.xticks([10, 20])
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig("plots/graph_full_scalability.png", dpi=300)
        plt.close()
        print(">> Saved: graph_full_scalability.png")
    except Exception as e:
        print(f"Error scalability plot 1: {e}")


def parse_full_log(filename):
    """Parse a raw benchmark log into per-round and per-client DataFrames."""
    round_data = []
    client_data = []

    current_method = None
    current_dataset = None
    current_trial = 0
    current_clients_acc = []

    exp_start_pattern = r"--- Running: (.*?) on (.*?) ---"
    trial_pattern = r"> Trial (\d+)/"

    client_pattern = (
        r"\[client \d+\].*?accuracy_train:\s*([\d\.]+).*?accuracy_test:\s*([\d\.]+)"
    )

    round_pattern = r"curr_round:\s*(\d+).*?curr_test_accuracy:\s*([\d\.]+)"

    print(f"Reading {filename}...")
    try:
        with open(filename, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()

                match_exp = re.search(exp_start_pattern, line)
                if match_exp:
                    current_method = match_exp.group(1).strip()
                    current_dataset = match_exp.group(2).strip()
                    continue

                match_trial = re.search(trial_pattern, line)
                if match_trial:
                    current_trial = int(match_trial.group(1))
                    continue

                match_client = re.search(client_pattern, line)
                if match_client and current_method:
                    train_acc = float(match_client.group(1)) * 100
                    test_acc = float(match_client.group(2)) * 100
                    current_clients_acc.append(train_acc)

                    client_data.append(
                        {
                            "Dataset": current_dataset,
                            "Method": current_method,
                            "Trial": current_trial,
                            "Client Test Acc": test_acc,
                        }
                    )

                match_round = re.search(round_pattern, line)
                if match_round and current_method and current_dataset:
                    round_num = int(match_round.group(1))
                    global_test_acc = float(match_round.group(2)) * 100

                    avg_train_acc = (
                        np.mean(current_clients_acc) if current_clients_acc else 0
                    )

                    round_data.append(
                        {
                            "Dataset": current_dataset,
                            "Method": current_method,
                            "Trial": current_trial,
                            "Round": round_num,
                            "Test Accuracy": global_test_acc,
                            "Train Accuracy": avg_train_acc,
                        }
                    )

                    current_clients_acc = []

    except FileNotFoundError:
        print("Log file not found!")
        return None, None

    return pd.DataFrame(round_data), pd.DataFrame(client_data)


def generate_graphs(df_round, df_client):
    """Write convergence, generalization-gap and fairness figures per dataset."""
    if df_round is None or df_round.empty:
        return

    datasets = df_round["Dataset"].unique()
    sns.set_theme(style="whitegrid")

    for ds in datasets:
        print(f"\n--- Processing Graphs for {ds} ---")

        subset_round = df_round[df_round["Dataset"] == ds]
        subset_client = df_client[df_client["Dataset"] == ds]

        plt.figure(figsize=(10, 6))
        sns.lineplot(
            data=subset_round,
            x="Round",
            y="Test Accuracy",
            hue="Method",
            style="Method",
            linewidth=2.5,
        )
        plt.title(f"Convergence Analysis ({ds})", fontsize=14, fontweight="bold")
        plt.ylabel("Test Accuracy (%)")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(title="Method", loc="lower right")
        plt.tight_layout()
        plt.savefig(f"plots/plot_{ds}_convergence.png", dpi=300)
        print(f">> Created: plot_{ds}_convergence.png")
        plt.close()

        target_methods = [
            m
            for m in subset_round["Method"].unique()
            if "Opt 2" in m or "Baseline" in m
        ]

        if target_methods:
            plt.figure(figsize=(10, 6))

            sns.lineplot(
                data=subset_round[subset_round["Method"].isin(target_methods)],
                x="Round",
                y="Train Accuracy",
                hue="Method",
                linestyle="--",
                alpha=0.7,
                legend=None,
            )
            sns.lineplot(
                data=subset_round[subset_round["Method"].isin(target_methods)],
                x="Round",
                y="Test Accuracy",
                hue="Method",
                linewidth=2.5,
            )

            plt.title(
                f"Generalization Gap ({ds}): Solid=Test, Dashed=Train",
                fontsize=14,
                fontweight="bold",
            )
            plt.ylabel("Accuracy (%)")
            plt.tight_layout()
            plt.savefig(f"plots/plot_{ds}_generalization.png", dpi=300)
            print(f">> Created: plot_{ds}_generalization.png")
            plt.close()

        plt.figure(figsize=(12, 6))
        sns.boxplot(
            data=subset_client, x="Method", y="Client Test Acc", palette="viridis"
        )
        sns.stripplot(
            data=subset_client, x="Method", y="Client Test Acc", color=".2", alpha=0.4
        )

        plt.title(
            f"Fairness Analysis ({ds}): Client Accuracy Distribution",
            fontsize=14,
            fontweight="bold",
        )
        plt.ylabel("Client Test Accuracy (%)")
        plt.xlabel("")
        plt.xticks(rotation=15)
        plt.tight_layout()
        plt.savefig(f"plots/plot_{ds}_fairness.png", dpi=300)
        print(f">> Created: plot_{ds}_fairness.png")
        plt.close()

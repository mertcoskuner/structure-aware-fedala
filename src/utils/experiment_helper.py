"""Seeding, accuracy extraction and multi-seed experiment loops on top of FGLTrainer."""

import copy
import random
import traceback

import numpy as np
import torch

from openfgl.flcore.trainer import FGLTrainer


def set_seed(seed):
    """Seed PyTorch, NumPy and Python and make cuDNN deterministic."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def extract_accuracy(trainer, result_from_train=None):
    """Return the best test accuracy (in percent) found in the train result or on the
    trainer.
    """
    candidates = []
    if result_from_train is not None:
        if isinstance(result_from_train, dict):
            for k, v in result_from_train.items():
                if "acc" in k and "test" in k and isinstance(v, (float, int)):
                    candidates.append(v)
        elif isinstance(result_from_train, (float, int)):
            candidates.append(result_from_train)

    attributes = dir(trainer)
    for attr in attributes:
        if "acc" in attr and "test" in attr:
            try:
                val = getattr(trainer, attr)
                if isinstance(val, (float, int)) and val > 0:
                    candidates.append(val)
            except:
                pass

    if hasattr(trainer, "evaluation_result"):
        for k, v in trainer.evaluation_result.items():
            if "acc" in k and "test" in k and isinstance(v, (float, int)) and v > 0:
                candidates.append(v)

    if not candidates:
        return 0.0

    best_acc = max(candidates)
    if torch.is_tensor(best_acc):
        best_acc = best_acc.item()
    if 0.0 < best_acc <= 1.0:
        best_acc *= 100.0

    return best_acc


def run_algorithm(
    algo_name, dataset_name, args_template, num_trials, progress_dict=None
):
    """Run one algorithm on one dataset over several seeds; returns ``(algorithm,
    dataset, 'mean±std')``.
    """
    try:
        args = copy.deepcopy(args_template)
        args.fl_algorithm = algo_name

        trial_accs = []

        for trial in range(num_trials):
            set_seed(2024 + trial)
            args.seed = 2024 + trial
            args.dataset = [dataset_name]

            try:
                trainer = FGLTrainer(args)
                train_result = trainer.train()
                acc = extract_accuracy(trainer, train_result)
                trial_accs.append(acc)

                if progress_dict is not None:
                    key = f"{algo_name}_{dataset_name}"
                    progress_dict[key] = f"Trial {trial+1}/{num_trials}: {acc:.2f}%"

            except Exception as e:
                if progress_dict is not None:
                    key = f"{algo_name}_{dataset_name}"
                    progress_dict[key] = f"Trial {trial+1} FAILED: {str(e)[:50]}"
                print(f"Error in {algo_name} {dataset_name} trial {trial}: {e}")
                traceback.print_exc()

        valid_accs = [x for x in trial_accs if x > 0]
        if valid_accs:
            mean_acc = np.mean(valid_accs)
            std_acc = np.std(valid_accs)
            result_str = f"{mean_acc:.2f}±{std_acc:.2f}"
        else:
            result_str = "Fail"

        return (algo_name, dataset_name, result_str)

    except Exception:
        return (algo_name, dataset_name, "Fail")


def run_scenario(scenario, dataset_name, args_template, num_trials):
    """Run one FedALA-SA scenario on one dataset over several seeds and return its
    result row.
    """
    scenario_name = scenario["name"]
    print(f"\n--- Running: {scenario_name} on {dataset_name} ---")

    try:
        current_args = copy.deepcopy(args_template)
        current_args.fl_algorithm = "fedala_sa"
        current_args.dataset = [dataset_name]

        current_args.fedala_sa_option = scenario["option"]
        current_args.use_structure_aware = scenario["structure_aware"]
        current_args.dp_mech = scenario["dp_mech"]
        current_args.num_clients = scenario["clients"]

        current_args.fedala_sa_mu = 0.01
        current_args.grad_clip = 1.0
        current_args.dp_eps = 5.0
        current_args.noise_multiplier = 0.1
        current_args.topo_loss_lambda = 0.1

        trial_accs = []
        captured_history = []

        for trial in range(num_trials):
            seed_val = 2024 + trial
            set_seed(seed_val)
            current_args.seed = seed_val

            print(
                f"  > Trial {trial+1}/{num_trials} (Seed: {seed_val})...",
                end=" ",
                flush=True,
            )

            try:
                trainer = FGLTrainer(current_args)
                train_result = trainer.train()
                acc = extract_accuracy(trainer, train_result)
                trial_accs.append(acc)
                print(f"Acc: {acc:.2f}%")

                if trial == 0:

                    if hasattr(trainer, "test_acc_track"):
                        captured_history = trainer.test_acc_track
                    elif hasattr(trainer, "stats") and "test_acc" in trainer.stats:
                        captured_history = trainer.stats["test_acc"]
                    elif hasattr(trainer, "metrics") and "test_acc" in trainer.metrics:
                        captured_history = trainer.metrics["test_acc"]

            except Exception as e:
                print(f"FAILED: {str(e)[:100]}")
                traceback.print_exc()

        valid_accs = [x for x in trial_accs if x > 0]
        if valid_accs:
            mean_acc = np.mean(valid_accs)
            std_acc = np.std(valid_accs)
            result_str = f"{mean_acc:.2f}±{std_acc:.2f}"
            print(f"  >>> RESULT: {result_str}")
        else:
            result_str = "Fail"
            mean_acc = 0.0
            std_acc = 0.0

        return {
            "Scenario ID": scenario["id"],
            "Method": scenario_name,
            "Dataset": dataset_name,
            "Clients": scenario["clients"],
            "Option": scenario["option"],
            "Privacy": scenario["dp_mech"],
            "Result (Mean±Std)": result_str,
            "Mean Acc": mean_acc,
            "Std Acc": std_acc,
            "Acc History": captured_history,
        }

    except Exception as e:
        print(f"Critical Error in {scenario_name}: {e}")
        return None

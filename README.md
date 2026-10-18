# Structure-Aware FedALA

Structure-aware personalized federated graph learning: extending FedALA with topology-weighted aggregation, proximal regularization, and degree-calibrated differential privacy, benchmarked on 7 graph datasets via OpenFGL.

This repository extends the **FedALA** personalized federated learning algorithm with mechanisms that use graph structure, and studies whether graph topology should drive both personalization and privacy calibration in federated *graph* learning. It is built inside a copy of the [OpenFGL](https://github.com/xkLi-Allen/OpenFGL) benchmark and reproduces the vanilla FedALA baseline before adding three structure-aware variants and a structure-aware differential privacy (DP) mechanism. Everything is benchmarked across 7 node-classification datasets under METIS subgraph partitioning with 10 and 20 clients, 3 seeds each. It originated as a graduate research project at Sabanci University.

## Results at a glance

Test accuracy (%), mean ± std over 3 seeds. Best method per row in **bold**. Full numbers in [`fedala_sa_final_results.csv`](fedala_sa_final_results.csv).

| Dataset | Clients | Baseline | Opt1 Degree | Opt3 Layers | Opt2 Proximal | Opt2 + DP |
|---|---|---|---|---|---|---|
| Cora | 10 | 81.38±0.15 | 81.29±0.17 | 80.57±0.35 | 82.11±0.45 | **83.62±0.38** |
| Cora | 20 | 78.48±0.38 | 78.27±0.09 | 79.96±0.15 | 79.30±0.36 | **80.63±0.44** |
| CiteSeer | 10 | 69.74±0.21 | 69.27±0.36 | 69.82±0.41 | 70.31±0.32 | **71.20±0.39** |
| CiteSeer | 20 | 67.48±0.24 | 67.39±0.24 | 68.11±0.04 | 69.65±0.12 | **69.70±0.35** |
| PubMed | 10 | 85.78±0.11 | 85.59±0.05 | 83.32±0.07 | **85.87±0.07** | 76.81±0.17 |
| PubMed | 20 | 84.98±0.07 | 84.58±0.15 | 82.61±0.08 | **85.00±0.04** | 77.45±0.22 |
| Photo | 10 | 90.94±0.14 | 90.81±0.18 | 89.41±0.16 | **91.04±0.32** | 89.93±0.04 |
| Photo | 20 | 89.65±0.42 | 89.37±0.36 | 88.80±0.24 | **90.20±0.23** | 88.72±0.31 |
| Computers | 10 | 87.40±0.23 | 87.29±0.21 | 85.99±0.90 | **87.73±0.13** | 85.58±0.22 |
| Computers | 20 | 87.57±0.06 | 87.28±0.21 | 86.66±0.32 | **87.79±0.19** | 85.32±0.18 |
| Chameleon | 10 | 62.91±0.08 | 60.23±1.51 | 58.60±0.70 | **63.76±0.60** | 62.35±0.45 |
| Chameleon | 20 | 62.00±0.70 | 61.75±0.37 | 60.05±0.90 | 62.02±0.66 | **62.06±0.43** |
| Actor | 10 | 28.21±0.66 | 28.45±0.66 | **30.40±0.66** | 29.67±0.11 | 30.05±0.67 |
| Actor | 20 | 25.31±0.14 | 25.37±0.20 | **28.62±0.09** | 26.31±0.10 | 27.77±0.18 |

Columns: **Baseline** = vanilla FedALA; **Opt1 Degree** = degree-weighted aggregation; **Opt3 Layers** = classifier-only ALA; **Opt2 Proximal** = proximal local training; **Opt2 + DP** = proximal variant with structure-aware Gaussian DP.

Takeaways: the proximal variant (Opt 2) is the most consistent improvement over the baseline (homophilous citation and co-purchase graphs); classifier-only ALA (Opt 3) helps most on the heterophilous **Actor** graph (+2.2 to +3.3 points); degree-weighted aggregation (Opt 1) is roughly neutral. The DP results are mixed and are discussed under [Limitations](#discussion-and-limitations).

<p align="center">
  <img src="plots/fedala_sa_ablation_study.png" alt="Ablation study across methods" width="48%">
  <img src="plots/fedala_sa_scalability.png" alt="Scalability from 10 to 20 clients" width="48%">
</p>
<p align="center">
  <img src="plots/plot_Cora_convergence.png" alt="Convergence on Cora" width="48%">
  <img src="plots/plot_Actor_convergence.png" alt="Convergence on Actor" width="48%">
</p>

## Method

**FedALA / ALA.** FedALA (Zhang et al., AAAI 2023) personalizes each client's model by learning a per-parameter mixing weight between the client's previous local model and the freshly received global model. For parameter `p`, the aggregated value is `w ⊙ p_local + (1 − w) ⊙ p_global`, where `w = σ(θ)` is an element-wise sigmoid gate trained by a few local Adam steps on the client's own data. This lets each client keep the parts of the global model that transfer while overriding the parts that do not. The gate training is implemented with `torch.func.functional_call` so gradients flow only into the ALA weights (`openfgl/flcore/fedala_sa/client.py`).

On top of this baseline, three structure-aware options and one DP mechanism are added:

- **Option 1 — Degree-weighted aggregation.** The server weights each client's contribution by `num_samples × avg_node_degree` instead of `num_samples` alone, giving denser subgraphs more influence during global aggregation (`fedala_sa/server.py`).
- **Option 2 — Proximal local training.** A FedProx-style term is added to the local loss, `L = L_task + (μ/2) · ||w − w_global||²`, which anchors local updates to the global model and stabilizes training under non-IID subgraphs (`train_prox` in `fedala_sa/client.py`).
- **Option 3 — Layer-wise / classifier-only ALA.** The adaptive mixing is restricted to the classifier layers, keeping the shared GNN feature extractor global while personalizing only the head.

**Structure-aware differential privacy** (`openfgl/utils/privacy_utils2.py`). During local training the DP variant computes per-sample gradients (loss with `reduction='none'`), clips them per sample (L1 clip for Laplace, L2 clip for Gaussian), averages, and adds calibrated noise to the parameters. The base per-query sensitivity is

```
sensitivity = 2 · lr · grad_clip / dataset_size
```

which is then scaled by a structure-aware multiplier tied to the client's average node degree:

```
multiplier = 1 + 0.1 · log(1 + avg_degree)
```

so that clients on denser subgraphs (which leak more structural signal per update) receive proportionally more noise. For the Gaussian mechanism the noise scale follows the standard `(ε, δ)` analytic form `σ = sensitivity · sqrt(2 · ln(1.25/δ)) / ε`, with the total budget split across `num_rounds × client_frac` queries.

Federation is simulated by METIS-partitioning each global graph into client subgraphs (subgraph-FL setting), using OpenFGL's data pipeline. The backbone model is a GCN.

## Built on OpenFGL

The bulk of this repository (the `openfgl/` package) is the [OpenFGL](https://github.com/xkLi-Allen/OpenFGL) federated graph learning library (MIT). OpenFGL provides the data partitioning, task/trainer abstractions, GNN models, and the client/server federation loop. The FedALA baseline itself is the algorithm of Zhang et al. (AAAI 2023).

The contribution of this repository is the structure-aware extension. The files that are new or substantially authored here are:

- `openfgl/flcore/fedala_sa/` — the structure-aware FedALA client and server (`client.py`, `server.py`, `__init__.py`, config).
- `openfgl/utils/privacy_utils2.py` — the structure-aware differential privacy mechanism.
- `main.py`, `args.py`, `structure_aware.py`, `reproduce.py`, `log_plots.py` and `src/` — the benchmark harness (5 methods × 7 datasets × 2 client counts × 3 seeds), the vanilla FedALA reproduction and the figures.
- small edits to `openfgl/utils/basic_utils.py` to register the `fedala_sa` algorithm.

See [`NOTICE`](NOTICE) for the exact attribution split.

## Discussion and limitations

- **The DP-beats-non-private result is not a free win.** On Cora and CiteSeer the DP variant (Opt2 + DP) scores *above* its non-private counterpart (83.62 vs 82.11 on Cora, 10 clients). This is almost certainly the injected noise acting as a regularizer on small, easily-overfit graphs rather than a genuine privacy-for-free result. The opposite holds on larger/denser graphs: on PubMed the same mechanism drops accuracy by 8–9 points (76.81 vs 85.87), and it hurts on Computers as well. The takeaway is that noise-as-regularization is dataset-dependent and should not be read as an accuracy benefit of privacy.
- **Loose privacy accounting.** The ε budget is split naively across queries (`ε_query = ε / (num_rounds · client_frac)`) with basic composition, not an RDP/moments accountant, and the structure-aware sensitivity multiplier is a heuristic (`1 + 0.1·log(1+degree)`) rather than a derived bound. The reported accuracies are therefore *not* accompanied by a tight, audited (ε, δ) guarantee; the DP results should be read as a mechanism study, not a formal privacy claim.
- **Modest and uneven gains.** Where the structure-aware variants help, the improvement over vanilla FedALA is typically 0.3–3.3 points. Hyperparameters (ALA learning rate, proximal μ, clip norm) were tuned primarily on Cora and reused elsewhere, so the numbers on other datasets are likely not at their per-dataset optimum.
- **Scope.** Single backbone (GCN), single partitioning scheme (METIS subgraph-FL), node classification only. No cross-silo vs cross-device distinction and no communication-cost analysis.

## Installation

Requires Python 3.10+. PyTorch and the PyTorch Geometric extension wheels must match your CUDA/CPU build; the experiments used torch 2.7.1 + CUDA 11.8.

```bash
git clone https://github.com/mertcoskuner/structure-aware-fedala.git
cd structure-aware-fedala

# create and activate a virtual environment, then:
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.7.1+cu118.html
pip install -r requirements.txt
pip install -e .
```

Datasets are **not** shipped with this repository. OpenFGL auto-downloads the Planetoid (Cora, CiteSeer, PubMed) and Amazon (Photo, Computers) datasets on first run; the heterophilous graphs (Chameleon, Actor) are fetched by their respective loaders. Subgraph partitions are regenerated into a local `data/` directory (git-ignored).

## Reproducing the experiments

```bash
python main.py --experiment reproduce          # vanilla FedALA baseline across the 7 datasets
python main.py --experiment structure_aware    # main benchmark: 5 methods x 7 datasets x 2 client counts x 3 seeds
python main.py --experiment log_plots --log_file benchmark_log.out   # figures from a saved benchmark log
```

`--experiment structure_aware` writes `fedala_sa_final_results.csv` and the ablation, scalability and convergence figures under `plots/`; `--datasets` narrows the run (default: all seven). `--experiment log_plots` parses a raw run log into per-dataset convergence, fairness and generalization plots. OpenFGL options (for example `--gpuid`) can be passed on the same command line.

For cluster runs, `slurm_fedala_sa.sh` and `slurm_reproduction.sh` are provided as generic Slurm templates (adjust `--partition`, GPU resources, and environment activation for your site). `run_all.sh` runs the full pipeline locally.

## Repository structure

```
structure-aware-fedala/
├── openfgl/                         # OpenFGL library (upstream, MIT)
│   ├── flcore/
│   │   ├── fedala/                  # upstream FedALA baseline + config
│   │   └── fedala_sa/               # NEW: structure-aware FedALA (client/server)
│   └── utils/
│       ├── basic_utils.py           # edited: algorithm registry
│       └── privacy_utils2.py        # NEW: structure-aware DP
├── main.py                          # NEW: entry point (--experiment structure_aware | reproduce | log_plots)
├── args.py                          # NEW: command-line options
├── structure_aware.py               # NEW: main benchmark runner
├── reproduce.py                     # NEW: FedALA baseline reproduction runner
├── log_plots.py                     # NEW: figures from a raw benchmark log
├── src/                             # NEW: scenario grid, experiment loops, plotting helpers
├── plots/                           # generated figures (ablation, convergence, ...)
├── fedala_sa_final_results.csv      # full 70-row benchmark table (mean±std, 3 seeds)
├── slurm_fedala_sa.sh               # generic Slurm template
├── requirements.txt
├── pyproject.toml
├── LICENSE                          # MIT (upstream OpenFGL copyright retained)
└── NOTICE                           # attribution split for the additions
```

## Citation and acknowledgments

This work builds directly on OpenFGL and FedALA. If you use it, please cite both.

```bibtex
@article{li2024openfgl,
  title   = {OpenFGL: A Comprehensive Benchmark for Federated Graph Learning},
  author  = {Li, Xunkai and Zhu, Yinlin and Pang, Boyang and Yan, Guochen and
             Yan, Yeyu and Li, Zening and Wu, Zhengyu and Zhang, Wentao and
             Li, Rong-Hua and Wang, Guoren},
  journal = {arXiv preprint arXiv:2408.16288},
  year    = {2024}
}

@inproceedings{zhang2023fedala,
  title     = {FedALA: Adaptive Local Aggregation for Personalized Federated Learning},
  author    = {Zhang, Jianqing and Hua, Yang and Wang, Hao and Song, Tao and
               Xue, Zhengui and Ma, Ruhui and Guan, Haibing},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2023}
}
```

## License

MIT. This repository retains the upstream OpenFGL copyright notice in [`LICENSE`](LICENSE); the structure-aware additions listed in [`NOTICE`](NOTICE) are also released under the MIT License.

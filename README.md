# AdaLocalSGD: Communication-Efficient Distributed Training

A PyTorch research framework for studying the trade-off between **model accuracy, synchronization frequency, and communication cost** in Local SGD and related federated optimization methods.

The framework supports fixed and adaptive synchronization, IID and Dirichlet Non-IID data partitions, multiple datasets and ResNet architectures, multi-seed experiments, communication/timing telemetry, statistical comparisons, and publication-ready plots.

> **Execution model:** workers are simulated as data partitions inside a single training process. This repository studies algorithmic synchronization and communication-round trade-offs; it does not implement a multi-machine distributed runtime or measure real network transfer between physical nodes.

## Research questions

- How does the local synchronization interval affect final test accuracy and communication rounds?
- How do fixed-interval and adaptive Local SGD behave under IID and Non-IID data?
- How do alternative aggregation and client-drift correction methods compare?
- How do results change as the number of simulated workers increases?

## Methods

The codebase provides the following runnable methods:

| Method | Description |
|---|---|
| `sgd` | Synchronous SGD baseline (`K = 1`). |
| `local_5`, `local_10`, `local_20`, `local_50`, `local_100` | Fixed-interval Local SGD. |
| `adalocalsgd` | Adaptive Local SGD; adjusts the synchronization interval using a parameter-drift signal. |
| `fedavg` | Dataset-size-weighted model aggregation. |
| `fedprox` | FedAvg-style aggregation with a proximal local objective. |
| `scaffold` | Control-variate correction for client drift with weighted aggregation. |
| `fednova` | Normalized aggregation accounting for each worker's local-step count. |
| `adacomm` | Adaptive communication schedule driven by an epoch-based rule. |

The automated benchmark pipeline evaluates the 11 methods from `local_5` through `adacomm`; the standalone synchronous `sgd` baseline is also available through the training entry points.

## Supported experimental setup

| Component | Options |
|---|---|
| Datasets | CIFAR-10, CIFAR-100, TinyImageNet-200 |
| Models | ResNet-18, ResNet-50 |
| Data partitions | IID, Dirichlet Non-IID |
| Simulated workers | Configurable; scalability presets include 2, 4, 8, and 16 |
| Repetitions | Configurable random seeds |
| Learning-rate scheduler | Cosine, Step |
| Analysis | Accuracy, communication rounds, timing, overhead, statistical tests, scalability |

Models are initialized from scratch (`weights=None`); pretrained ImageNet weights are not used.

## Repository layout

```text
.
├── analysis/                  # Statistical analysis, tables, scalability and plots
├── common/                    # Training engine, methods, models, data and telemetry
├── config/                    # Dataset path configuration
├── figs/                      # Existing research figures
├── plots/                     # Publication-ready PNG and PDF figures
├── results/                   # Aggregated CSV results and Markdown summaries
├── scripts/
│   └── run_reviewer1.py       # Configurable end-to-end benchmark pipeline
├── main.py                    # IID training entry point
├── noniidmain.py              # Non-IID training entry point
├── review.py                  # Multi-seed and learning-rate ablation workflow
├── generate_plots.py          # Original experiment plot generator
└── requirements.txt
```

Generated run logs, checkpoints, downloaded datasets, and machine-specific scheduler logs are intentionally excluded from version control. Aggregated result tables and figures are included for inspection.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/chanduchowdary8978/AdaLocalSGD-Communication-Efficient-Distributed-Training.git
cd AdaLocalSGD-Communication-Efficient-Distributed-Training

python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch and TorchVision pair compatible with your CUDA or CPU environment if the versions resolved by pip are not suitable for your system. GPU telemetry is optional; training can run without an NVIDIA GPU.

## Dataset configuration

Datasets are downloaded by TorchVision (and cached locally) when they are not found at a configured path. Dataset paths are centralized in `config/dataset_paths.py`.

Optional environment-variable overrides:

```bash
# Linux / macOS
export ADALOCALSGD_CIFAR10_PATH="$HOME/datasets/cifar-10-batches-py"
export ADALOCALSGD_CIFAR100_PATH="$HOME/datasets/cifar-100-python"
export ADALOCALSGD_TINYIMAGENET_PATH="$HOME/datasets/tiny-imagenet-200"
```

```powershell
# Windows PowerShell
$env:ADALOCALSGD_CIFAR10_PATH = "D:\Datasets\cifar-10-batches-py"
$env:ADALOCALSGD_CIFAR100_PATH = "D:\Datasets\cifar-100-python"
$env:ADALOCALSGD_TINYIMAGENET_PATH = "D:\Datasets\tiny-imagenet-200"
```

If a configured directory is unavailable, the loader falls back to the local `./data` directory and allows the dataset loader to download the data.

## Run an experiment

### IID training

```bash
python main.py \
  --method local_20 \
  --dataset cifar10 \
  --model resnet18 \
  --workers 4 \
  --seed 42 \
  --scheduler cosine
```

### Non-IID training

```bash
python noniidmain.py \
  --method adalocalsgd \
  --dataset cifar10 \
  --model resnet18 \
  --workers 4 \
  --seed 42 \
  --scheduler cosine
```

### Run the complete benchmark pipeline

```bash
python scripts/run_reviewer1.py
```

The pipeline runs a configurable main comparison sweep and a separate worker-scalability sweep. The default configuration is substantial and may take hours or longer depending on the hardware and selected datasets/models.

Useful subsets:

```bash
# Small method/dataset/seed subset
python scripts/run_reviewer1.py \
  --datasets cifar10 \
  --models resnet18 \
  --methods local_5 local_20 local_100 adalocalsgd fedavg \
  --seeds 42

# Main comparison without the scalability sweep
python scripts/run_reviewer1.py --no-scalability

# Rebuild analysis from existing logs without launching training
python scripts/run_reviewer1.py --dry-run

# Inspect all available options
python scripts/run_reviewer1.py --help
```

The pipeline skips completed runs by default. Use `--no-skip-existing` to rerun them.

## Included results

The `results/` directory contains aggregated CSV files and readable Markdown summaries. The `plots/` directory contains corresponding publication-style figures in PNG and PDF formats.

One example slice from the archived method-comparison table is shown below. It is **not** a universal ranking; it is a specific configuration from the recorded experiments.

**CIFAR-10 · ResNet-18 · 4 simulated workers · IID · 5 seeds**

| Method | Mean final test accuracy (%) | Std. (%) | Mean communication rounds |
|---|---:|---:|---:|
| Local SGD, K=5 | 84.594 | 0.340 | 1,960 |
| Local SGD, K=20 | 83.858 | 0.257 | 490 |
| Local SGD, K=100 | 84.206 | 0.269 | 98 |
| AdaLocalSGD | 84.374 | 0.327 | 435.4 |
| FedAvg | 84.144 | 0.420 | 490 |

These values are read from `results/method_comparison.csv`. Accuracy is reported as a percentage. Results depend on dataset, model, partition, worker count, seed, and training configuration.

### Selected figures

**Accuracy across methods**

![Method comparison accuracy](plots/pub_method_comparison_accuracy.png)

**Communication rounds across methods**

![Method comparison communication rounds](plots/pub_method_comparison_comm_rounds.png)

**Scalability speedup under IID partitioning**

![IID scalability speedup](plots/pub_scalability_speedup_iid.png)

**Scalability efficiency under Non-IID partitioning**

![Non-IID scalability efficiency](plots/pub_scalability_efficiency_noniid.png)

## Output files

Experiments generate output under the following directories (created when needed):

- `logs/`: per-run CSV logs and training telemetry.
- `checkpoints/`: saved model checkpoints.
- `results/`: aggregated result tables and analysis summaries.
- `plots/`: generated figures.

The analysis modules provide statistical comparisons (including paired tests, confidence intervals, and effect sizes), communication/timing summaries, and worker-scalability summaries. Check the generated tables for the exact sample counts and experimental settings before interpreting a result.

## Reproducibility notes and limitations

- Set and record the random seed for each run; the benchmark pipeline supports multiple seeds.
- Dataset partitions, model initialization, and hardware/runtime conditions can affect measured results.
- Worker scalability is simulated in one process. Reported communication rounds are algorithmic synchronization counts, not measured network packets or physical cluster bandwidth.
- Runtime and memory measurements are hardware-dependent; compare them only under documented, controlled conditions.
- The repository contains aggregated experiment outputs, not the original datasets or per-run checkpoints/logs.

## Acknowledgements and references

The implementations are informed by the following distributed optimization methods. Please cite the original papers when using the corresponding algorithms:

- McMahan et al. — *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg, 2017).
- Li et al. — *Federated Optimization in Heterogeneous Networks* (FedProx, 2020).
- Karimireddy et al. — *SCAFFOLD: Stochastic Controlled Averaging for Federated Learning* (2020).
- Wang et al. — *Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization* (FedNova, 2020).
- Wang and Joshi — *Adaptive Communication Strategies to Achieve the Best Error-Runtime Trade-off in Local-Update SGD* (2019).

## License

No license has been added yet. Unless a license is provided, all rights are reserved by the copyright holder; please contact the repository owner before reusing or redistributing the code.

# Federated Learning on CIFAR-10 with Flower and PyTorch

This CS 268 project demonstrates Federated Averaging (FedAvg) on CIFAR-10. Multiple simulated clients train locally on separate IID partitions, Flower aggregates their model updates, and the server evaluates the global model after each round.

The repository also includes:

- a short installation smoke simulation
- a full federated experiment with early stopping
- a shipped checkpoint for prediction without retraining
- an interactive prediction demo
- a centralized training baseline

> Federated learning keeps raw training examples local to each simulated client, but this demo does **not** provide a formal privacy guarantee such as differential privacy or secure aggregation.

## Project structure

```text
CS268-Federated-Learning/
├── pytorchexample/
│   ├── model.py              # shared CNN used by training and inference
│   ├── config.py             # shared runtime defaults and environment overrides
│   ├── task.py               # CIFAR-10 loading, local train, and evaluation
│   ├── client_app.py         # Flower ClientApp
│   ├── server_app.py         # Flower ServerApp, FedAvg, early stopping
│   └── check_install.py      # dependency/model/checkpoint check
├── simulate.py               # configurable local Flower simulation
├── simulate_quick.py         # 2 clients × 1 bounded-data round smoke simulation
├── predict.py                # predict a fixed CIFAR-10 sample
├── predict_demo.py           # full test set/custom image demo
├── centralized_train.py      # centralized comparison experiment
├── best_fl_model.pt          # shipped federated checkpoint
├── pyproject.toml            # project metadata and runtime dependencies
└── requirements.txt          # delegates to pyproject.toml
```

## Requirements

- Python 3.10, 3.11, 3.12, or 3.13
- Internet access for installation and the first CIFAR-10 download
- Several GB of available disk space for PyTorch, Flower/Ray, and dataset caches
- CPU works everywhere; CUDA and Apple MPS can be selected explicitly where supported

> **Dataset note:** CIFAR-10 is not included in this repository and should not be committed to Git. The first command that needs the dataset downloads it automatically and stores it in the local Hugging Face cache. Later runs reuse that cache, including `--offline` mode.

## Installation

### macOS or Linux

```bash
git clone https://github.com/iceink21/CS268-Federated-Learning.git
cd CS268-Federated-Learning

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e .
python -m pytorchexample.check_install
```

### Windows PowerShell

```powershell
git clone https://github.com/iceink21/CS268-Federated-Learning.git
Set-Location CS268-Federated-Learning

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e .
python -m pytorchexample.check_install
```

If PowerShell blocks `Activate.ps1`, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

`pyproject.toml` is the single source of truth for runtime dependencies. `requirements.txt` only delegates to it, so either of these installs the same project environment:

```bash
python -m pip install -e .
# or
python -m pip install -r requirements.txt
```

## Recommended first run

Run the installation check first. It does not download CIFAR-10 or start training:

```bash
python -m pytorchexample.check_install
```

Expected final line:

```text
Installation check passed.
```

Run the offline unit tests with:

```bash
python -m unittest discover -s tests -v
```

Then run the small Flower smoke simulation:

```bash
python simulate_quick.py
```

This uses 2 clients, 1 round, 512 training samples per client, and a 512-image global evaluation subset. The first run downloads CIFAR-10. Successful output files are written to:

```text
artifacts/
├── fl_round_results.json
├── best_model.pt
└── last_model.pt
```

The smoke simulation verifies that Flower, Ray, CIFAR-10 loading, client training, server aggregation, evaluation, and checkpoint saving work together. Its accuracy is not meaningful because it uses one round and deliberately small data subsets.

## Run the full federated experiment

```bash
python simulate.py
```

Defaults:

- 5 simulated clients
- maximum 100 rounds
- 2 local epochs per round
- batch size 128
- SGD learning rate 0.05
- early stopping patience 7
- CPU execution for predictable multi-process behavior

Useful overrides:

```bash
# Smaller experiment
python simulate.py --clients 3 --rounds 10

# Use automatic device selection inside clients/server
python simulate.py --device auto

# CUDA example: allocate a fractional GPU resource to each Ray client
python simulate.py --device cuda --client-gpus 0.2

# Separate output folder
python simulate.py --rounds 20 --output-dir artifacts/run-20

# Show all options
python simulate.py --help
```

The simulation uses Flower's public `run_simulation` API. Runtime arguments are forwarded to the ServerApp and Ray ClientApp workers through project-specific `FL_*` environment variables, so the local Python entry point does not rely on Flower private APIs.

### Training output files

For a normal run, the output directory contains:

- `fl_round_results.json`: per-round test loss, accuracy, best accuracy, patience, and early-stop state
- `best_model.pt`: the checkpoint from the best global evaluation round
- `last_model.pt`: the final checkpoint before completion or early stopping

The committed `best_fl_model.pt` is a separate demonstration checkpoint and is not overwritten by training.

## Test the shipped model

The first prediction run downloads CIFAR-10 if it is not cached:

```bash
python predict.py
```

It prints predictions for 20 reproducibly selected test images and saves `prediction_demo.png`.

After the dataset is cached, force offline mode with:

```bash
python predict.py --offline
# equivalent:
FL_OFFLINE=1 python predict.py
```

Additional examples:

```bash
python predict.py --num-images 50
python predict.py --device cpu
python predict.py --model artifacts/best_model.pt
```

If `--offline` is used before CIFAR-10 exists in the local Hugging Face cache, the script exits with instructions instead of a long library traceback.

## Interactive prediction demo

```bash
python predict_demo.py
```

Or select a mode directly:

```bash
python predict_demo.py 1            # full 10,000-image accuracy
python predict_demo.py 2            # classify images in demo_images/
python predict_demo.py 3            # modes 1 and 2
python predict_demo.py 4            # visual 20-image CIFAR-10 sample
python predict_demo.py 4 --offline  # use the local dataset cache only
```

For custom images, place JPG, PNG, WEBP, or BMP files in `demo_images/`. CIFAR-10 contains only these classes:

```text
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
```

Custom internet images are outside the CIFAR-10 training distribution, so confidence scores should be treated as a demonstration rather than a reliability guarantee.

## Centralized baseline

```bash
python centralized_train.py
```

A shorter run:

```bash
python centralized_train.py --epochs 10 --output-dir artifacts/centralized-10
```

The centralized script imports the same `Net` class as federated training and prediction, preventing model/checkpoint schema drift. Its training recipe still includes stronger augmentation, label smoothing, and a cosine scheduler, so it should be described as a tuned centralized comparison rather than a strictly controlled FedAvg ablation.

## Configuration

`pyproject.toml` contains defaults used by `flwr run` and documents the experiment configuration. `simulate.py` accepts equivalent command-line options and supplies them to the public simulation API.

| Setting | Default |
|---|---:|
| `num-server-rounds` | 100 |
| `fraction-evaluate` | 0.5 |
| `local-epochs` | 2 |
| `learning-rate` | 0.05 |
| `batch-size` | 128 |
| `seed` | 42 |
| `device` | `cpu` |
| `early-stop-patience` | 7 |
| `early-stop-min-delta` | 0.001 |
| `output-dir` | `artifacts` |
| `max-train-samples` | `0` (all) |
| `max-validation-samples` | `0` (all) |
| `max-test-samples` | `0` (all) |

## Model architecture

All entry points import `pytorchexample.model.Net`:

```text
Input: 3 × 32 × 32
  → Conv-BN-ReLU ×2, 64 channels, MaxPool
  → Conv-BN-ReLU ×2, 128 channels, MaxPool
  → Conv-BN-ReLU ×2, 256 channels, MaxPool
  → Flatten
  → Dropout(0.5)
  → Linear(4096 → 512), ReLU
  → Dropout(0.5)
  → Linear(512 → 10)
```

The convolution bias parameters are retained because they are present in the shipped checkpoint. The installation check verifies that `best_fl_model.pt` loads with `strict=True`.

## How FedAvg works

For client `k`, let `n_k` be its local sample count and let `n` be the total samples participating in a round. After local training produces client weights `w_k`, FedAvg computes:

```text
w_next = Σ_k (n_k / n) × w_k
```

Flower's `FedAvg` strategy performs the weighted aggregation using the `num-examples` metric returned by each ClientApp.

## Troubleshooting

### `ModuleNotFoundError`

Confirm that the virtual environment is active and reinstall from the repository root:

```bash
python -m pip install -e .
python -m pytorchexample.check_install
```

### CIFAR-10 is unavailable in offline mode

Run once without `--offline` while connected to the internet:

```bash
python predict.py
```

### Simulation uses too much memory

Reduce clients, batch size, or per-client CPU allocation:

```bash
python simulate.py --clients 2 --rounds 2 --batch-size 64 --client-cpus 1
```

### CUDA was requested but is unavailable

Use CPU, or ensure the PyTorch build and Ray worker resource settings can access CUDA:

```bash
python simulate.py --device cpu
```

## Historical experiment result

The committed `fl_round_results.json` and `best_fl_model.pt` represent the original course experiment. Its best reported global test accuracy was 91.18% at round 57, with early stopping at round 64. New runs are written under `artifacts/` so these reference files remain unchanged.

## Credits

The initial project structure was based on Flower's `quickstart-pytorch` example, licensed under Apache-2.0. Federated aggregation uses Flower's built-in `FedAvg` strategy.

# Federated Learning on CIFAR-10 (Flower + PyTorch)

This is my project for CS 268 Artificial Intelligence. The topic is Federated Learning (FL): training a model across many machines at once without any of the raw data ever leaving a single machine.

The starting point was Flower's [`quickstart-pytorch`](https://flower.ai) example, but I extended it quite a bit. I implemented FedAvg directly on the Flower framework, added a prediction script that runs fully offline, and built in an early-stopping mechanism so I can demo it live in class without depending on the network mid-lecture.

> **Course:** CS 268, Artificial Intelligence
> **Topic:** Federated Learning, privacy-preserving distributed learning
> **Base project:** [adap/flower's quickstart-pytorch example](https://github.com/adap/flower/tree/main/examples/quickstart-pytorch) (Apache-2.0)

---

## Table of Contents

- [What this project does](#what-this-project-does)
- [Project structure](#project-structure)
- [Model architecture](#model-architecture)
- [Federated code overview](#federated-code-overview)
- [Installation](#installation)
- [How to use](#how-to-use)
- [Experimental results](#experimental-results)
- [How FedAvg works](#how-fedavg-works)
- [Things to know before you start](#things-to-know-before-you-start)
- [Credits](#credits)

---

## What this project does

The idea behind Federated Learning is that instead of gathering everyone's data into one place and training there, we send the "model" to the data instead. Each client (here they're simulated, not real machines) trains on its own data, then sends back only "how the weights changed." Never the raw data.

Roughly, each round looks like this:

1. The server sends the current model weights to the clients
2. Each client trains for a few epochs on its own data
3. It sends the updated weights back (raw data stays put)
4. The server averages the weights, weighted by how many samples each client has (that's FedAvg)
5. Repeat until you're satisfied, or until early stopping kicks in

The demo path in this repo is `simulate.py`, which uses the real Flower framework. It wires `ClientApp`/`ServerApp` together with the `FedAvg` strategy and runs it in memory, so I can show live in class that the FL mechanism actually works.

## Project structure

```
CS268-Federated-Learning/
├── pytorchexample/            # the real Flower app code (called by simulate.py)
│   ├── __init__.py
│   ├── task.py                 # model definition + data loading + train()/test()
│   ├── client_app.py           # client side: train/evaluate
│   └── server_app.py           # server side: FedAvg, early stopping, saving results
├── simulate.py                 # runs the real Flower demo (in-process)
├── simulate_quick.py           # a shortened version of simulate.py
├── predict.py                  # loads best_fl_model.pt for testing (shows 20 images)
├── predict_demo.py             # full-featured prediction demo with a menu
├── centralized_train.py        # centralized training baseline, for comparison with FL
├── pyproject.toml              # dependencies + config
├── fl_round_results.json       # log of the Flower-native run
├── best_fl_model.pt            # pre-trained model ~91%, ships with the repo, no retraining needed
├── demo_images/                # empty folder for dropping in your own images to classify
├── *.png                       # saved prediction result images for later reference
└── LICENSE                      # Apache-2.0 inherited from adap/flower
```


## Model architecture

`pytorchexample/task.py::Net` is a small VGG-style CNN, deliberately chosen to match the centralized baseline so the comparison is fair. I'm not pitting models of different sizes against each other:

```
Input (3×32×32)
 → ConvBlock(3→64)   [Conv-BN-ReLU ×2, MaxPool]   → 16×16
 → ConvBlock(64→128) [Conv-BN-ReLU ×2, MaxPool]   →  8×8
 → ConvBlock(128→256)[Conv-BN-ReLU ×2, MaxPool]   →  4×4
 → Flatten → Dropout(0.5) → Linear(4096→512) → ReLU
 → Dropout(0.5) → Linear(512→10)
```

Trained with SGD (momentum 0.9, weight decay 5e-4) plus normalization using CIFAR-10's mean/std, and augmentation with random crop and horizontal flip during training.

## Federated code overview

First, a quick intro to what Flower (`flwr`) is. It's an open-source framework built specifically for Federated Learning, not tied to any one ML library. You can use it with PyTorch, TensorFlow, JAX, or scikit-learn all the same. The core architecture splits into two sides: `ServerApp` (drives the training rounds, receives weights and averages them) and `ClientApp` (trains on its own data). These map exactly onto `server_app.py`/`client_app.py` in this project. The way weights get averaged is factored out into a separate abstraction called a `Strategy`. Here I use `FedAvg`, which Flower provides out of the box (via `strategy.FedAvg` in `server_app.py`). Flower supports both a simulation mode (many clients on one machine, which is what this project uses via `_run_simulation()`) and a real mode distributed across many machines.

Here's a quick rundown of what each file does:

| File | Role |
|---|---|
| `pytorchexample/task.py` | Defines `Net` (the model), loads/splits CIFAR-10 for each client, and the `train()`/`test()` functions shared by both client and server |
| `pytorchexample/client_app.py` | Flower's `ClientApp`. Defines what each client does per round: receive weights from the server, train on its own data (`task.train()`), send back new weights plus a sample count (`num-examples`) |
| `pytorchexample/server_app.py` | Flower's `ServerApp`. Sets the strategy to `FedAvg`, collects/averages weights from all clients, checks early stopping, saves results and the final model |
| `simulate.py` | Glue code that takes the `ClientApp`/`ServerApp` above, wires them together, and calls Flower's `_run_simulation()` directly (in-process, not via `flwr run`) |


## Installation

You need Python 3.9+ (I used 3.13.2), about 1 GB of free space, and internet access the first time you run it, to download CIFAR-10. After that it's cached, so you can go offline.

```bash
git clone https://github.com/iceink21/CS268-Federated-Learning.git
cd CS268-Federated-Learning
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .
```

That's it, five commands and you're set. Dependencies are pinned in `pyproject.toml`: `flwr[simulation]>=1.28.0`, `flwr-datasets[vision]>=0.6.0`, `torch==2.8.0`, `torchvision==0.23.0`.

## How to use

### 1. Run the real Flower FL demo (`simulate.py`)

This calls Flower's `_run_simulation()` directly, in-process, instead of using `flwr run .` (which doesn't work on the Python 3.13 I'm on: the SuperNode gets stuck at `pending` and never moves. I spent quite a while trying to fix it and eventually went this route instead).

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python simulate.py
```

It simulates 5 clients (adjustable via `NUM_CLIENTS` in `simulate.py`). The current default is max 100 rounds, batch size 128, which you can tune in the `[tool.flwr.app.config]` section of `pyproject.toml`. There's real early stopping (patience 7 rounds, min_delta 0.001, the same numbers as the FedAvg config in the report). When it finishes you get `fl_round_results.json` and `final_model.pt`. It was originally set to just 20 rounds / batch 64 so it would finish quickly for a live in-class demo, so if you want to demo live, drop `num-server-rounds` in `pyproject.toml` back down. Otherwise 100 rounds takes much longer.

### 2. Test the shipped model (`predict.py`)

`predict.py` loads `best_fl_model.pt` (the model committed with the repo) and tests it on images from the CIFAR-10 test set, then shows a correct/incorrect prediction table. No retraining, just run it.

```bash
source .venv/bin/activate
cd CS268-Federated-Learning

python predict.py
# → shows the correct/incorrect table, saves the image prediction_demo.png
```

A few other things worth knowing:
- `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` are already set in the script, so once CIFAR-10 is cached the first time, re-runs never touch the network again
- The device is picked automatically: MPS (on Mac) > CUDA > CPU
- Everything is seeded, so results are identical no matter how many times you run it

### 3. Full prediction demo (`predict_demo.py`)

This one has a menu to choose from, using the same model as `predict.py` (`best_fl_model.pt`).

```bash
source .venv/bin/activate
cd CS268-Federated-Learning
python predict_demo.py          # opens the menu
python predict_demo.py 3        # or skip the menu and go straight to a mode (1=A, 2=B, 3=both, 4=random sample)
```

- Part A: real accuracy on the full 10,000-image CIFAR-10 test set (the ~91% figure in the report comes from this model)
- Part B: if you want to try classifying your own images, drop `.jpg`/`.png` files into `demo_images/` (the empty folder prepared for you) and re-run. If the folder is empty it skips this part automatically and tells you how to use it

### Other scripts that come along for the ride

| Script | What it does |
|---|---|
| `centralized_train.py` | Non-distributed baseline. Trains a single model on the full dataset, for comparison with FL |
| `simulate_quick.py` | A shortened-round version of `simulate.py` for a quick check that the code still runs |

## Experimental results

| Round | Acc | Round | Acc | Round | Acc | Round | Acc | Round | Acc | Round | Acc | Round | Acc | Round | Acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10.00 | 9 | 71.34 | 17 | 82.50 | 25 | 86.38 | 33 | 87.86 | 41 | 89.91 | 49 | 90.15 | **57** | **91.18** |
| 2 | 25.31 | 10 | 73.33 | 18 | 83.86 | 26 | 86.58 | 34 | 88.52 | 42 | 89.44 | 50 | 90.13 | 58 | 90.86 |
| 3 | 39.29 | 11 | 76.54 | 19 | 83.24 | 27 | 86.69 | 35 | 88.77 | 43 | 89.34 | 51 | 90.70 | 59 | 90.20 |
| 4 | 48.04 | 12 | 77.69 | 20 | 84.90 | 28 | 87.52 | 36 | 88.47 | 44 | 89.79 | 52 | 90.60 | 60 | 91.12 |
| 5 | 57.52 | 13 | 79.31 | 21 | 85.38 | 29 | 87.84 | 37 | 88.68 | 45 | 89.98 | 53 | 90.35 | 61 | 90.96 |
| 6 | 63.91 | 14 | 79.72 | 22 | 84.65 | 30 | 87.92 | 38 | 88.89 | 46 | 90.21 | 54 | 90.71 | 62 | 90.79 |
| 7 | 65.79 | 15 | 80.11 | 23 | 85.62 | 31 | 87.49 | 39 | 89.47 | 47 | 89.67 | 55 | 90.72 | 63 | 91.03 |
| 8 | 67.19 | 16 | 81.74 | 24 | 86.68 | 32 | 87.90 | 40 | 89.74 | 48 | 90.49 | 56 | 90.76 | 64 | 91.07 |

Early stopping (patience=7) triggered at round 64 because the 91.18% at round 57 wasn't beaten for 7 consecutive rounds (58 to 64).

## How FedAvg works

In each round, for every client (say there are `K` of them):

1. Receive the current weights `w_t` from the server
2. Train on its own data for `E` epochs, getting `w_t^k`
3. The server takes everyone's weights and averages them, weighted:

```
w_(t+1) = Σ_k ( n_k / n ) * w_t^k
```

`n_k` is the number of samples for client `k`, `n` is the total sum. This is exactly what `strategy.FedAvg` in `server_app.py` does, via the `num-examples` value each client reports back. No magic hidden anywhere.

## Things to know before you start
- CIFAR-10 is downloaded only on the first run of the script; after that the `HF_*_OFFLINE=1` variables let it always run offline
- No GPU needed. The script picks the device automatically

## Credits

The base of this project (`pytorchexample/` and the original example skeleton) comes from `quickstart-pytorch` in [`adap/flower`](https://github.com/adap/flower) under Apache-2.0 (see `LICENSE`). The early stopping, the glue that makes `_run_simulation()` run in-process, and all the prediction/visualization tooling I built on top myself for this course project. FedAvg itself uses Flower's built-in `strategy.FedAvg` directly (see `server_app.py`) rather than a from-scratch reimplementation.

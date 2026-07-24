"""Flower ServerApp using FedAvg, global evaluation, and early stopping."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.config import get_config
from pytorchexample.model import Net, pick_device
from pytorchexample.task import load_centralized_dataset, seed_everything, test

app = ServerApp()

_round_results: list[dict] = []
_best_acc = float("-inf")
_patience_counter = 0
_best_arrays: ArrayRecord | None = None
_last_arrays: ArrayRecord | None = None
_early_stop_patience = 7
_early_stop_min_delta = 0.001
_eval_batch_size = 128
_device_name = "cpu"
_seed = 42
_max_test_samples = 0


class _EarlyStop(Exception):
    """Internal signal used to stop ``FedAvg.start`` once patience is exhausted."""


def _clone_arrays(arrays: ArrayRecord) -> ArrayRecord:
    state_dict = {
        key: value.detach().cpu().clone()
        for key, value in arrays.to_torch_state_dict().items()
    }
    return ArrayRecord(state_dict)


def _save_arrays(arrays: ArrayRecord, path: Path) -> None:
    torch.save(arrays.to_torch_state_dict(), path)


@app.main()
def main(grid: Grid, context: Context) -> None:
    global _round_results, _best_acc, _patience_counter
    global _best_arrays, _last_arrays, _early_stop_patience
    global _early_stop_min_delta, _eval_batch_size, _device_name, _seed
    global _max_test_samples

    _round_results = []
    _best_acc = float("-inf")
    _patience_counter = 0
    _best_arrays = None
    _last_arrays = None

    fraction_evaluate = get_config(context.run_config, "fraction-evaluate")
    num_rounds = get_config(context.run_config, "num-server-rounds")
    learning_rate = get_config(context.run_config, "learning-rate")
    save_model = get_config(context.run_config, "save-model")
    output_dir = Path(get_config(context.run_config, "output-dir"))
    _early_stop_patience = get_config(context.run_config, "early-stop-patience")
    _early_stop_min_delta = get_config(context.run_config, "early-stop-min-delta")
    _eval_batch_size = get_config(context.run_config, "batch-size")
    _device_name = get_config(context.run_config, "device")
    _seed = get_config(context.run_config, "seed")
    _max_test_samples = get_config(context.run_config, "max-test-samples")

    if num_rounds <= 0:
        raise ValueError("num-server-rounds must be greater than zero")
    if not 0.0 <= fraction_evaluate <= 1.0:
        raise ValueError("fraction-evaluate must be between 0 and 1")

    seed_everything(_seed)
    initial_arrays = ArrayRecord(Net().state_dict())
    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    try:
        result = strategy.start(
            grid=grid,
            initial_arrays=initial_arrays,
            train_config=ConfigRecord({"lr": learning_rate}),
            num_rounds=num_rounds,
            evaluate_fn=global_evaluate,
        )
        _last_arrays = _clone_arrays(result.arrays)
    except _EarlyStop:
        pass

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "fl_round_results.json"
    results_path.write_text(json.dumps(_round_results, indent=2), encoding="utf-8")
    print(f"\n[FL] Results saved to {results_path} ({len(_round_results)} rounds)")

    if save_model:
        if _last_arrays is None:
            raise RuntimeError("Training ended without producing model arrays")
        last_path = output_dir / "last_model.pt"
        _save_arrays(_last_arrays, last_path)
        print(f"[FL] Last model saved to {last_path}")

        if _best_arrays is not None:
            best_path = output_dir / "best_model.pt"
            _save_arrays(_best_arrays, best_path)
            print(f"[FL] Best model saved to {best_path}")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    global _round_results, _best_acc, _patience_counter
    global _best_arrays, _last_arrays

    _last_arrays = _clone_arrays(arrays)

    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict(), strict=True)
    device = pick_device(_device_name)
    test_dataloader = load_centralized_dataset(
        batch_size=_eval_batch_size, max_samples=_max_test_samples
    )
    test_loss, test_acc = test(model, test_dataloader, device)

    improved = test_acc > _best_acc + _early_stop_min_delta
    if improved:
        _best_acc = test_acc
        _patience_counter = 0
        _best_arrays = _clone_arrays(arrays)
        status = "improved"
    else:
        _patience_counter += 1
        status = f"no improvement ({_patience_counter}/{_early_stop_patience})"

    print(
        f"[FL Round {server_round:3d}] "
        f"accuracy={test_acc * 100:.2f}% loss={test_loss:.4f} - {status}"
    )

    early_stop = _patience_counter >= _early_stop_patience
    _round_results.append(
        {
            "round": server_round,
            "test_loss": round(test_loss, 4),
            "acc_pct": round(test_acc * 100, 2),
            "best_acc_pct": round(_best_acc * 100, 2),
            "patience": _patience_counter,
            "early_stop": early_stop,
        }
    )

    if early_stop:
        print(
            f"[FL] Early stopping at round {server_round}; "
            f"best accuracy={_best_acc * 100:.2f}%"
        )
        raise _EarlyStop

    return MetricRecord({"accuracy": test_acc, "loss": test_loss})

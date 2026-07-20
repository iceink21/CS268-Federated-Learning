"""pytorchexample: A Flower / PyTorch app."""

import json
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.task import Net, load_centralized_dataset, test

# Create ServerApp
app = ServerApp()

# Early-stopping state (module-level so evaluate_fn can access it)
_round_results: list[dict] = []
_best_acc: float = 0.0
_patience_counter: int = 0
EARLY_STOP_PATIENCE: int = 3   # stop if no improvement for this many consecutive rounds
EARLY_STOP_MIN_DELTA: float = 0.002  # minimum improvement to reset patience


@app.main()
def main(grid: Grid, context: Context) -> None:
    global _round_results, _best_acc, _patience_counter
    _round_results = []
    _best_acc = 0.0
    _patience_counter = 0

    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    strategy = FedAvg(fraction_evaluate=fraction_evaluate)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    # Write results JSON for report use
    with open("fl_round_results.json", "w") as f:
        json.dump(_round_results, f, indent=2)
    print(f"\n[FL] Results saved to fl_round_results.json ({len(_round_results)} rounds)")

    if context.run_config["save-model"]:
        print("\nSaving final model to disk...")
        state_dict = result.arrays.to_torch_state_dict()
        torch.save(state_dict, "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    global _round_results, _best_acc, _patience_counter

    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_dataloader = load_centralized_dataset()
    test_loss, test_acc = test(model, test_dataloader, device)

    # --- Early-stopping logic (monitoring) ---
    improved = test_acc > _best_acc + EARLY_STOP_MIN_DELTA
    if improved:
        _best_acc = test_acc
        _patience_counter = 0
        status = "improved ✓"
    else:
        _patience_counter += 1
        status = f"no improvement ({_patience_counter}/{EARLY_STOP_PATIENCE})"

    print(
        f"[FL Round {server_round:2d}] "
        f"Accuracy: {test_acc*100:.2f}%  Loss: {test_loss:.4f}  — {status}"
    )
    if _patience_counter >= EARLY_STOP_PATIENCE:
        print(
            f"[FL] Early stopping triggered at round {server_round} "
            f"(best accuracy: {_best_acc*100:.2f}%)"
        )

    _round_results.append({
        "round": server_round,
        "accuracy": round(test_acc, 4),
        "loss": round(test_loss, 4),
        "best_acc_so_far": round(_best_acc, 4),
        "patience_counter": _patience_counter,
        "early_stop_triggered": _patience_counter >= EARLY_STOP_PATIENCE,
    })

    return MetricRecord({"accuracy": test_acc, "loss": test_loss})

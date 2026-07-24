"""Run the Flower app locally through Flower's public simulation API."""

from __future__ import annotations

import argparse
from pathlib import Path

from flwr.simulation import run_simulation

from pytorchexample.client_app import app as client_app
from pytorchexample.config import DEFAULTS, set_environment
from pytorchexample.server_app import app as server_app


def build_parser(
    default_rounds: int = 100,
    default_clients: int = 5,
    default_local_epochs: int = 2,
    default_batch_size: int = 128,
    default_max_train_samples: int = 0,
    default_max_validation_samples: int = 0,
    default_max_test_samples: int = 0,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the CIFAR-10 federated-learning simulation locally."
    )
    parser.add_argument("--rounds", type=int, default=default_rounds)
    parser.add_argument("--clients", type=int, default=default_clients)
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument("--local-epochs", type=int, default=default_local_epochs)
    parser.add_argument(
        "--learning-rate", type=float, default=DEFAULTS["learning-rate"]
    )
    parser.add_argument(
        "--fraction-evaluate", type=float, default=DEFAULTS["fraction-evaluate"]
    )
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument(
        "--device",
        choices=("cpu", "auto", "cuda", "mps"),
        default=DEFAULTS["device"],
        help="cpu is the safest default for multi-process simulation",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(DEFAULTS["output-dir"])
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=DEFAULTS["early-stop-patience"],
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=DEFAULTS["early-stop-min-delta"],
    )
    parser.add_argument("--max-train-samples", type=int, default=default_max_train_samples)
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=default_max_validation_samples,
    )
    parser.add_argument("--max-test-samples", type=int, default=default_max_test_samples)
    parser.add_argument("--client-cpus", type=float, default=1.0)
    parser.add_argument("--client-gpus", type=float, default=0.0)
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(
    default_rounds: int = 100,
    default_clients: int = 5,
    default_local_epochs: int = 2,
    default_batch_size: int = 128,
    default_max_train_samples: int = 0,
    default_max_validation_samples: int = 0,
    default_max_test_samples: int = 0,
) -> None:
    args = build_parser(
        default_rounds,
        default_clients,
        default_local_epochs,
        default_batch_size,
        default_max_train_samples,
        default_max_validation_samples,
        default_max_test_samples,
    ).parse_args()

    if args.rounds <= 0:
        raise SystemExit("--rounds must be greater than zero")
    if args.clients <= 0:
        raise SystemExit("--clients must be greater than zero")
    if args.batch_size <= 0 or args.local_epochs <= 0:
        raise SystemExit("--batch-size and --local-epochs must be greater than zero")
    if min(args.max_train_samples, args.max_validation_samples, args.max_test_samples) < 0:
        raise SystemExit("sample limits must be zero or greater")
    if args.client_cpus <= 0 or args.client_gpus < 0:
        raise SystemExit("client resources must be non-negative and CPUs must be positive")

    set_environment(
        {
            "num-server-rounds": args.rounds,
            "fraction-evaluate": args.fraction_evaluate,
            "local-epochs": args.local_epochs,
            "learning-rate": args.learning_rate,
            "batch-size": args.batch_size,
            "save-model": not args.no_save_model,
            "output-dir": str(args.output_dir),
            "seed": args.seed,
            "device": args.device,
            "early-stop-patience": args.early_stop_patience,
            "early-stop-min-delta": args.early_stop_min_delta,
            "max-train-samples": args.max_train_samples,
            "max-validation-samples": args.max_validation_samples,
            "max-test-samples": args.max_test_samples,
        }
    )

    print(
        "Starting Flower simulation: "
        f"clients={args.clients}, rounds={args.rounds}, device={args.device}, "
        f"output={args.output_dir}"
    )
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=args.clients,
        backend_config={
            "client_resources": {
                "num_cpus": args.client_cpus,
                "num_gpus": args.client_gpus,
            }
        },
        verbose_logging=args.verbose,
    )


if __name__ == "__main__":
    main()

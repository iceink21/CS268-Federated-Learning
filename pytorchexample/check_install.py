"""Fast local installation and checkpoint compatibility check."""

from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path

REQUIRED_IMPORTS = (
    "flwr",
    "flwr_datasets",
    "datasets",
    "torch",
    "torchvision",
    "matplotlib",
    "PIL",
)


def main() -> None:
    failures: list[str] = []
    print("Checking Python dependencies...")
    for module_name in REQUIRED_IMPORTS:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", None)
            if version is None and module_name == "PIL":
                version = importlib.metadata.version("pillow")
            print(f"  OK  {module_name:<14} {version or '(version unavailable)'}")
        except Exception as exc:  # noqa: BLE001 - report every missing dependency
            failures.append(f"{module_name}: {exc}")
            print(f"  FAIL {module_name:<14} {exc}")

    if failures:
        details = "\n".join(f"- {item}" for item in failures)
        raise SystemExit(
            "\nInstallation check failed. Re-run `python -m pip install -e .`.\n"
            + details
        )

    import torch

    from pytorchexample.model import Net

    print("\nChecking model forward pass...")
    model = Net().eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, 32, 32))
    if tuple(output.shape) != (2, 10):
        raise SystemExit(f"Unexpected model output shape: {tuple(output.shape)}")
    print("  OK  model output shape is (2, 10)")

    checkpoint = Path(__file__).resolve().parents[1] / "best_fl_model.pt"
    print("\nChecking shipped checkpoint...")
    if not checkpoint.exists():
        raise SystemExit(f"Missing checkpoint: {checkpoint}")
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    print(f"  OK  {checkpoint.name} loads with strict=True")
    print("\nInstallation check passed.")


if __name__ == "__main__":
    main()

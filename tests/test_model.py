"""Tests that do not require a dataset download."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from pytorchexample.model import Net, pick_device


class ModelTests(unittest.TestCase):
    def test_forward_shape(self) -> None:
        model = Net().eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (2, 10))

    def test_shipped_checkpoint_is_compatible(self) -> None:
        checkpoint = Path(__file__).resolve().parents[1] / "best_fl_model.pt"
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        Net().load_state_dict(state_dict, strict=True)

    def test_cpu_device(self) -> None:
        self.assertEqual(pick_device("cpu").type, "cpu")


if __name__ == "__main__":
    unittest.main()

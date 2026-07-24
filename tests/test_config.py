from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from pytorchexample.config import get_config


class ConfigTests(unittest.TestCase):
    def test_context_value_overrides_default(self) -> None:
        self.assertEqual(get_config({"batch-size": 64}, "batch-size"), 64)

    def test_environment_overrides_context(self) -> None:
        with patch.dict(os.environ, {"FL_BATCH_SIZE": "32"}, clear=False):
            self.assertEqual(get_config({"batch-size": 64}, "batch-size"), 32)

    def test_boolean_parsing(self) -> None:
        with patch.dict(os.environ, {"FL_SAVE_MODEL": "false"}, clear=False):
            self.assertFalse(get_config({}, "save-model"))


if __name__ == "__main__":
    unittest.main()

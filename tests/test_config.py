from __future__ import annotations

import unittest
from pathlib import Path

from mathwriting_rl.config import load_model_config, load_train_config


class ConfigTests(unittest.TestCase):
    def test_all_shipped_configs_validate(self) -> None:
        root = Path(__file__).resolve().parents[1] / "configs"
        for path in (root / "models").glob("*.json"):
            with self.subTest(path=path):
                load_model_config(path)
        for path in (root / "train").glob("*.json"):
            with self.subTest(path=path):
                load_train_config(path)


if __name__ == "__main__":
    unittest.main()

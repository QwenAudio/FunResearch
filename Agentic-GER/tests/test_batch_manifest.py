import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_ger.evaluation import evaluate_en, evaluate_zh


class BatchManifestTests(unittest.TestCase):
    def test_invalid_ids_fail_before_loading_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = {"tasks": 2, "complete": 2, "status": "complete"}
            (root / "batch_summary.json").write_text(json.dumps(batch), encoding="utf-8")
            for ids in (["one", "one"], ["one", "  "], ["one", None]):
                (root / "manifest.jsonl").write_text(
                    "".join(json.dumps({"run_id": key}) + "\n" for key in ids), encoding="utf-8"
                )
                for module in (evaluate_en, evaluate_zh):
                    with self.subTest(ids=ids, evaluator=module.__name__):
                        with patch("sys.argv", ["evaluate", "--run-root", tmp]):
                            with self.assertRaisesRegex(SystemExit, "run_id"):
                                module.main()

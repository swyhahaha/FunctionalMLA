from __future__ import annotations

import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ArtifactIntegrityTest(unittest.TestCase):
    def test_prompt_manifest(self) -> None:
        manifest = json.loads(
            (ROOT / "data" / "benchmarks" / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(manifest["datasets"]), 4)
        for name, entry in manifest["datasets"].items():
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), name)
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(),
                entry["sha256"],
            )
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), entry["count"])
            self.assertEqual(entry["count"], 200)
            self.assertTrue(all(str(row.get("prompt", "")).strip() for row in rows))

    def test_full_result_matrix(self) -> None:
        path = ROOT / "results" / "full_matrix.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 192)

        expected_methods = {
            "Native GQA/MHA Draft",
            "Partial-RoPE Reconstruction",
            "Functional Reconstruction (Ours)",
        }
        expected_datasets = {"HumanEval", "Alpaca", "NQ", "CNN/DM"}
        cells = Counter()
        for row in rows:
            self.assertIn(row["reconstruction"], expected_methods)
            self.assertIn(row["dataset"], expected_datasets)
            self.assertEqual(int(row["num_prompts"]), 200)
            self.assertGreaterEqual(float(row["acceptance_pct"]), 0.0)
            self.assertLessEqual(float(row["acceptance_pct"]), 100.0)
            self.assertGreater(float(row["output_tok_s"]), 0.0)
            self.assertGreater(float(row["total_tok_s"]), 0.0)
            key = (
                row["converter"],
                row["backend"],
                row["draft_to_verifier"],
                row["reconstruction"],
            )
            cells[key] += 1

        self.assertEqual(len(cells), 48)
        self.assertEqual(set(cells.values()), {4})

    def test_anonymous_release_has_no_known_identifiers(self) -> None:
        forbidden = (
            "shi" + "weiye",
            "swy" + "hahaha",
            "swy" + "41",
            "block" + "elite",
            "47.94." + "205.88",
            "proxy" + "graph",
        )
        extensions = {".py", ".md", ".json", ".csv", ".txt"}
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            text = path.read_text(encoding="utf-8-sig", errors="ignore").lower()
            for token in forbidden:
                self.assertNotIn(token, text, f"{token} leaked in {path}")


if __name__ == "__main__":
    unittest.main()

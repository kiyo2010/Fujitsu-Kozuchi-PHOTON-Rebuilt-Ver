"""Standard-library diagnostic checks; this does not exercise model inference."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from photon_adapter.roofline_auditor import MAX_BYTES, linear_roofline, scan_cpp_vector_mentions

ROOT = Path(__file__).resolve().parents[1]


class RooflineAuditTest(unittest.TestCase):
    def test_additive_crossing(self):
        for b, regime in [(20, "memory_bound"), (21, "compute_bound")]:
            r = linear_roofline(b, 2304, 2304, 2, 2, 2, 100)
            self.assertEqual(r["regime"], regime)
            self.assertEqual(r["first_compute_bound_integer_batch"], 21)
            self.assertEqual(Fraction(r["continuous_crossing"]), Fraction(5760, 283))
            self.assertEqual(Fraction(r["total_bytes"]), 2304**2 * 2 + b * 4608 * 2)
            self.assertEqual(Fraction(r["arithmetic_intensity_flops_per_byte"]), Fraction(r["flops"], int(r["total_bytes"])))

    def test_exact_ridge_no_cross_and_invalid_inputs(self):
        tie = linear_roofline(1, 2, 2, 2, 1, "1/15", 100)
        self.assertEqual(tie["continuous_crossing"], "1")
        self.assertEqual(tie["regime"], "compute_bound")
        self.assertEqual(tie["first_compute_bound_integer_batch"], 1)
        for peak in ("1/5", "9/10"):
            r = linear_roofline(100000, 2, 2, 2, 1, peak, 100)
            self.assertIsNone(r["first_compute_bound_integer_batch"])
            self.assertEqual(r["regime"], "memory_bound")
        for n in ("0", "-1", "nan", "inf", "2/0", "1e999999999"):
            with self.assertRaises(ValueError):
                linear_roofline(1, 2, 2, "1", "1", "1", n)

    def test_live_repository_file_as_read_only_fixture(self):
        source = ROOT / "src" / "hiergen_model.h"
        original = source.read_bytes()
        lines = original.decode("utf-8").splitlines()
        matches = scan_cpp_vector_mentions(source)["hint_lines"]
        seen = [lines[i - 1].strip() for i in matches]
        self.assertIn("std::vector<llama_token> verify_tokens;", seen)
        self.assertIn("std::vector<std::vector<double>> draft_probs;", seen)
        self.assertNotIn("std::vector<llama_token> tokens;", seen)
        self.assertEqual(original, source.read_bytes())

    def test_lexical_positive_and_negative_controls(self):
        snippet = """std::vector<int> outside;
for (auto x : vec) {
  if (ready()) { std :: vector<int> confirmed; }
  /* std::vector<int> comment; { */
  const char *s = "std::vector<int> quoted; {}";
  const char *r = R"TAG(std::vector<int> raw; {})TAG";
  // std::vector<int> another_comment; {
}
for (auto x : vec) std::vector<int> unbraced;
while (true) {
  std::vector<int> second;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.cpp"
            p.write_text(snippet, encoding="utf-8")
            self.assertEqual(scan_cpp_vector_mentions(p)["hint_lines"], [3, 11])
            p.write_bytes(b"x" * (MAX_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "source exceeds"):
                scan_cpp_vector_mentions(p)

    def test_cli_json_and_errors(self):
        def cli(*args):
            return subprocess.run(
                [sys.executable, "-B", "-m", "photon_adapter.roofline_auditor", *map(str, args)],
                capture_output=True, text=True, cwd=ROOT, timeout=5,
            )
        r = cli("linear", "--batch", 21, "--d-in", 2304, "--d-out", 2304,
                "--weight-bytes", 2, "--activation-bytes", 2, "--peak-tflops", 2, "--bandwidth-gbs", 100)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["first_compute_bound_integer_batch"], 21)
        source = ROOT / "src" / "hiergen_model.h"
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        r = cli("scan-cpp", source)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(json.loads(r.stdout)["hint_lines"])
        self.assertEqual(before, hashlib.sha256(source.read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "pipe"
            os.mkfifo(fifo)
            for bad in (tmp, fifo, Path(tmp) / "missing.cpp"):
                r = cli("scan-cpp", bad)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertEqual(r.stdout, "")
                self.assertIn("error:", r.stderr)

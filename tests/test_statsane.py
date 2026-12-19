"""Comprehensive unit and CLI tests for Stats Sanity (`statsane`)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent

# Support running from both raw `stats-sanity/stats-sanity/tests` and release `gh/tests`
SRC_CANDIDATES = [
    ROOT_DIR / "src",
    ROOT_DIR / "stats-sanity" / "scripts",
    ROOT_DIR / "skills" / "statsane" / "scripts",
]
for cand in SRC_CANDIDATES:
    if (cand / "statsane.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break

import statsane  # noqa: E402
from engine.arithmetic_rules import grim_check  # noqa: E402
from engine.adjustments import audit_family, audit_table_adjustments, normalise_method  # noqa: E402
from engine.models import (  # noqa: E402
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNKNOWN,
    STATUS_WARNING,
    scipy_available,
)
from engine.schema_loader import parse_apa_tests, parse_simple_yaml  # noqa: E402
from engine.stat_recompute import (  # noqa: E402
    adjustment_check,
    bh_adjust,
    bonferroni_adjust,
    chi2_p_value,
    diagnose_adjustment,
    f_p_value,
    holm_adjust,
    holm_check,
    norm_p_value,
    recompute_and_compare,
    t_p_value,
)

EXAMPLES_DIR = ROOT_DIR / "examples" / "submission-eve-results"
CLI_PATH = Path(statsane.__file__).resolve()


class TestPurePythonCDFs(unittest.TestCase):
    def test_known_values_without_scipy(self) -> None:
        self.assertAlmostEqual(norm_p_value(1.959963984540054, tails="two"), 0.05, places=6)
        self.assertAlmostEqual(norm_p_value(1.959963984540054, tails="one"), 0.025, places=6)
        self.assertAlmostEqual(t_p_value(2.048407, 28, tails="two"), 0.05, places=5)
        self.assertAlmostEqual(f_p_value(4.12, 2, 45), 0.022755, places=4)
        self.assertAlmostEqual(chi2_p_value(6.50, 2), 0.038774, places=5)

    def test_optional_scipy_crosscheck(self) -> None:
        if not scipy_available():
            self.skipTest("scipy not installed; pure-Python CDF path tested independently")
        pv_t = recompute_and_compare(
            label="t-check",
            test_type="t",
            statistic=2.5,
            df1=28,
            reported_p=0.0185,
        )
        self.assertEqual(pv_t.backend, "pure-python+scipy")
        self.assertIsNotNone(pv_t.scipy_max_diff)
        self.assertLess(pv_t.scipy_max_diff, 1e-10)

        pv_f = recompute_and_compare(
            label="F-check",
            test_type="F",
            statistic=4.12,
            df1=2,
            df2=45,
            reported_p=0.0228,
        )
        self.assertLess(pv_f.scipy_max_diff, 1e-10)

        pv_chi = recompute_and_compare(
            label="chi2-check",
            test_type="chi2",
            statistic=6.50,
            df1=2,
            reported_p=0.0388,
        )
        self.assertLess(pv_chi.scipy_max_diff, 1e-10)

    def test_one_tailed_vs_two_tailed(self) -> None:
        pv_two = recompute_and_compare(
            label="z two",
            test_type="z",
            statistic=1.96,
            reported_p=0.025,
            tails="two",
        )
        self.assertEqual(pv_two.status, STATUS_FAIL)
        self.assertTrue(pv_two.decision_flip is False)
        self.assertIn("one-tailed", pv_two.note)

        pv_one = recompute_and_compare(
            label="z one",
            test_type="z",
            statistic=1.96,
            reported_p=0.025,
            tails="one",
        )
        self.assertEqual(pv_one.status, STATUS_PASS)

    def test_reported_p_bounds_at_alpha(self) -> None:
        # z = 2 gives a two-sided p-value of about .0455.
        cases = [
            ("<", .10, None, STATUS_PASS, False),
            ("<=", .10, None, STATUS_PASS, False),
            ("<", .05, True, STATUS_PASS, False),
            ("<=", .05, None, STATUS_PASS, False),
            ("<=", .049, True, STATUS_PASS, False),
            (">", .01, None, STATUS_PASS, False),
            (">=", .01, None, STATUS_PASS, False),
            (">", .05, False, STATUS_FAIL, True),
            (">=", .05, False, STATUS_FAIL, True),
            ("<", .04, True, STATUS_FAIL, False),
            ("=", .046, True, STATUS_PASS, False),
        ]
        for op, bound, reported_sig, status, flip in cases:
            with self.subTest(op=op, bound=bound):
                check = recompute_and_compare(
                    label="bound", test_type="z", statistic=2,
                    reported_p=bound, reported_op=op, alpha=.05, tails="two",
                )
                self.assertIs(check.reported_sig, reported_sig)
                self.assertEqual(check.status, status)
                self.assertIs(check.decision_flip, flip)
                if status == STATUS_FAIL and not flip:
                    self.assertIn("Numeric mismatch", check.note)

    def test_check_text_accepts_ambiguous_upper_bound(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "check-text", "--text", "z = 2, p < .10"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("DECISION FLIP", proc.stdout)

    def test_alpha_decision_flip_and_missing_df(self) -> None:
        flip = recompute_and_compare(
            label="flip",
            test_type="t",
            statistic=1.85,
            df1=28,
            reported_p=0.042,
            alpha=0.05,
            tails="two",
        )
        self.assertEqual(flip.status, STATUS_FAIL)
        self.assertTrue(flip.decision_flip)
        self.assertAlmostEqual(flip.recomputed_p, 0.07489, places=4)

        unk = recompute_and_compare(
            label="missing-df",
            test_type="t",
            statistic=2.31,
            df1=None,
            reported_p=0.029,
        )
        self.assertEqual(unk.status, STATUS_UNKNOWN)
        self.assertIsNone(unk.recomputed_p)


class TestHolmFamily(unittest.TestCase):
    RAW = ["0.03", "0.01", "0.011", "0.60"]

    def test_decision_flip_fixture_keeps_input_order(self) -> None:
        adjusted = holm_adjust(self.RAW)
        self.assertEqual([str(v) for v in adjusted], ["0.06", "0.04", "0.04", "0.60"])
        # The two equal adjusted values need the running maximum:
        # 0.011 * 3 = 0.033 would otherwise sit below 0.01 * 4 = 0.04.
        self.assertEqual(adjusted[1], adjusted[2])

    def test_correct_report_still_shows_the_adjustment_flip(self) -> None:
        rows = holm_check(self.RAW, ["0.06", "0.04", "0.04", "0.60"])
        self.assertFalse(any(r["value_mismatch"] for r in rows))
        self.assertEqual([r["decision_flip"] for r in rows], [True, False, False, False])

    def test_unadjusted_values_flip_only_the_first_decision(self) -> None:
        rows = holm_check(self.RAW, self.RAW)
        self.assertEqual([r["decision_flip"] for r in rows], [True, False, False, False])
        self.assertEqual([r["value_mismatch"] for r in rows], [True, True, True, False])

    def test_wrong_adjusted_value_without_a_decision_flip(self) -> None:
        rows = holm_check(self.RAW, ["0.06", "0.04", "0.045", "0.60"])
        self.assertEqual([r["value_mismatch"] for r in rows], [False, False, True, False])
        self.assertFalse(rows[2]["decision_flip"])

    def test_report_cannot_create_a_flip(self) -> None:
        row = holm_check([0.04], [0.08])[0]
        self.assertTrue(row["value_mismatch"])
        self.assertFalse(row["decision_flip"])

    def test_alpha_boundary_and_tolerance(self) -> None:
        row = holm_check(["0.025", "0.9"], ["0.0495", "0.9"])[0]
        self.assertFalse(row["value_mismatch"])
        self.assertTrue(row["decision_flip"])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            holm_adjust([])
        for bad in ("NaN", "Infinity", -0.1, 1.1, "bad"):
            with self.assertRaises(ValueError):
                holm_check([bad], [0.1])
            with self.assertRaises(ValueError):
                holm_check([0.1], [bad])
        with self.assertRaises(ValueError):
            holm_check([0.1], [0.1], alpha=0)
        with self.assertRaises(ValueError):
            holm_check([0.1], [0.1], tol=-1)

    def test_caps_at_one_and_rejects_length_mismatch(self) -> None:
        self.assertEqual([str(v) for v in holm_adjust(["0.6", "0.9"])], ["1", "1"])
        self.assertEqual([str(v) for v in holm_adjust(["0.4", "0.6"])], ["0.8", "0.8"])
        with self.assertRaises(ValueError):
            holm_check(["0.01"], [])


class TestBonferroniAndBenjaminiHochberg(unittest.TestCase):
    RAW = ["0.03", "0.01", "0.011", "0.60"]

    def test_bonferroni_values_and_cap(self) -> None:
        self.assertEqual(
            [str(v) for v in bonferroni_adjust(self.RAW)], ["0.12", "0.04", "0.044", "1"]
        )
        self.assertEqual([str(v) for v in bonferroni_adjust(["0.3"])], ["0.3"])

    def test_bh_step_up_keeps_input_order_and_running_minimum(self) -> None:
        # Sorted 0.01, 0.011, 0.03, 0.60 give 0.04, 0.022, 0.04, 0.60 before the
        # running minimum from the top rank: 0.011 pulls 0.01 down to 0.022.
        adjusted = bh_adjust(self.RAW)
        self.assertEqual([str(v) for v in adjusted], ["0.04", "0.022", "0.022", "0.60"])
        self.assertEqual(adjusted[1], adjusted[2])

    def test_bh_second_hand_checked_family(self) -> None:
        adjusted = bh_adjust(["0.01", "0.04", "0.03", "0.005"])
        self.assertEqual([str(v) for v in adjusted], ["0.02", "0.04", "0.04", "0.02"])

    def test_methods_differ_on_the_same_family(self) -> None:
        holm = [str(v) for v in holm_adjust(self.RAW)]
        self.assertEqual(holm, ["0.06", "0.04", "0.04", "0.60"])
        self.assertNotEqual(holm, [str(v) for v in bh_adjust(self.RAW)])
        self.assertNotEqual(holm, [str(v) for v in bonferroni_adjust(self.RAW)])

    def test_bonferroni_check_flags_only_the_first_row(self) -> None:
        rows = adjustment_check(self.RAW, ["0.12", "0.04", "0.044", "1"], "bonferroni")
        self.assertFalse(any(r["value_mismatch"] for r in rows))
        self.assertEqual([r["decision_flip"] for r in rows], [True, False, False, False])

    def test_bh_correct_report_has_no_flip(self) -> None:
        rows = adjustment_check(self.RAW, ["0.04", "0.022", "0.022", "0.60"], "bh")
        self.assertFalse(any(r["value_mismatch"] for r in rows))
        self.assertFalse(any(r["decision_flip"] for r in rows))

    def test_bh_value_mismatch_without_a_flip(self) -> None:
        rows = adjustment_check(self.RAW, ["0.04", "0.022", "0.03", "0.60"], "bh")
        self.assertEqual([r["value_mismatch"] for r in rows], [False, False, True, False])
        self.assertFalse(rows[2]["decision_flip"])

    def test_holm_values_labelled_as_bh_are_flagged(self) -> None:
        rows = adjustment_check(self.RAW, ["0.06", "0.04", "0.04", "0.60"], "bh")
        self.assertEqual([r["value_mismatch"] for r in rows], [True, True, True, False])

    def test_bh_boundary_uses_strict_less_than(self) -> None:
        row = adjustment_check(["0.025", "0.9"], ["0.05", "0.9"], "bh")[0]
        self.assertFalse(row["value_mismatch"])
        self.assertTrue(row["decision_flip"])

    def test_adjustment_check_holm_matches_holm_check(self) -> None:
        reported = ["0.06", "0.04", "0.045", "0.60"]
        self.assertEqual(
            adjustment_check(self.RAW, reported, "holm"), holm_check(self.RAW, reported)
        )

    def test_diagnose_names_matching_methods(self) -> None:
        holm_only = diagnose_adjustment(self.RAW, ["0.06", "0.04", "0.04", "0.60"])
        self.assertEqual(
            holm_only, {"bonferroni": False, "holm": True, "bh": False, "unadjusted": False}
        )
        self.assertTrue(diagnose_adjustment(self.RAW, ["0.04", "0.022", "0.022", "0.60"])["bh"])

    def test_diagnose_catches_unadjusted_values_labelled_as_corrected(self) -> None:
        flags = diagnose_adjustment(self.RAW, self.RAW)
        self.assertTrue(flags["unadjusted"])
        self.assertFalse(any(flags[m] for m in ("bonferroni", "holm", "bh")))

    def test_single_p_value_matches_every_method(self) -> None:
        flags = diagnose_adjustment(["0.2"], ["0.2"])
        self.assertTrue(all(flags.values()))

    def test_invalid_inputs(self) -> None:
        for fn in (bonferroni_adjust, bh_adjust):
            with self.assertRaises(ValueError):
                fn([])
            for bad in ("NaN", "Infinity", -0.1, 1.1, "bad"):
                with self.assertRaises(ValueError):
                    fn([bad])
        with self.assertRaises(ValueError):
            adjustment_check(self.RAW, self.RAW, "sidak")
        with self.assertRaises(ValueError):
            adjustment_check(self.RAW, self.RAW[:2], "bh")
        with self.assertRaises(ValueError):
            adjustment_check(self.RAW, self.RAW, "bh", alpha=1)
        with self.assertRaises(ValueError):
            diagnose_adjustment(self.RAW, self.RAW[:3])


class TestGrimAndArithmetic(unittest.TestCase):
    def test_grim_impossible_and_valid(self) -> None:
        bad = grim_check(label="bad", mean_str="3.33", n=10, items=1)
        self.assertEqual(bad.grim_status, STATUS_FAIL)
        self.assertFalse(bad.grim_valid)
        self.assertEqual(bad.nearest_valid_mean, "3.30")

        good = grim_check(label="good", mean_str="3.40", n=10, items=1)
        self.assertEqual(good.grim_status, STATUS_PASS)
        self.assertTrue(good.grim_valid)

        missing = grim_check(label="missing", mean_str="3.40", n=None)
        self.assertEqual(missing.grim_status, STATUS_UNKNOWN)

    def test_grim_rounding_boundaries_half_even_vs_half_up(self) -> None:
        # 25 / 8 = 3.125 -> 3.12 under half-even, 3.13 under half-up
        he_pass = grim_check(label="he", mean_str="3.12", n=8, rounding="half-even")
        self.assertEqual(he_pass.grim_status, STATUS_PASS)

        he_warn = grim_check(label="he-warn", mean_str="3.13", n=8, rounding="half-even")
        self.assertEqual(he_warn.grim_status, STATUS_WARNING)

        hu_pass = grim_check(label="hu", mean_str="3.13", n=8, rounding="half-up")
        self.assertEqual(hu_pass.grim_status, STATUS_PASS)

        hu_warn = grim_check(label="hu-warn", mean_str="3.12", n=8, rounding="half-up")
        self.assertEqual(hu_warn.grim_status, STATUS_WARNING)

    def test_grimmer_sd_check(self) -> None:
        # Valid integer sample: [3, 3, 4, 4, 3, 3, 4, 4, 3, 3] -> n=10, S=34, mean=3.40
        # SS = 6*9 + 4*16 = 54 + 64 = 118 -> var = (118 - 115.6)/9 = 2.4/9 = 0.266666 -> sd = 0.516398 -> 0.52
        valid_sd = grim_check(label="sd-ok", mean_str="3.40", n=10, sd_str="0.52")
        self.assertEqual(valid_sd.grim_status, STATUS_PASS)
        self.assertEqual(valid_sd.grimmer_status, STATUS_PASS)

        # Impossible SD=0.50 at n=10, mean=3.40
        bad_sd = grim_check(label="sd-bad", mean_str="3.40", n=10, sd_str="0.50")
        self.assertEqual(bad_sd.grimmer_status, STATUS_FAIL)

    def test_yaml_parser_and_apa_parser(self) -> None:
        yml = """
alpha: 0.05
rounding: half-up
percentage_checks:
  - k: k
    n: n
    pct: pct
    scale: 100
"""
        parsed = parse_simple_yaml(yml)
        self.assertEqual(parsed["alpha"], 0.05)
        self.assertEqual(parsed["rounding"], "half-up")
        self.assertEqual(parsed["percentage_checks"][0]["pct"], "pct")

        claims = parse_apa_tests(
            "Result: t(28) = 1.85, p = .042 (one-tailed). Also F(2, 45) = 4.12, p = 0.023 and t() = 2.1, p = 0.04."
        )
        self.assertEqual(len(claims), 3)
        self.assertEqual(claims[0].tails, "one")
        self.assertEqual(claims[1].test_type, "F")
        self.assertIsNone(claims[2].df1)


class TestEndToEndFixturesAndNonOverwrite(unittest.TestCase):
    def test_clean_control_passes(self) -> None:
        report = statsane.audit_target(
            EXAMPLES_DIR / "clean_results.csv",
            rules_path=EXAMPLES_DIR / "rules.json",
        )
        self.assertEqual(report.status, STATUS_PASS)
        self.assertEqual(report.summary_counts["fail"], 0)
        self.assertEqual(report.summary_counts["warning"], 0)
        self.assertEqual(report.sanity_score, 100)

    def test_submission_eve_fixture_catches_all_planted_errors_without_overwriting(self) -> None:
        csv_path = EXAMPLES_DIR / "results.csv"
        before_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()

        report = statsane.audit_target(EXAMPLES_DIR)
        after_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        self.assertEqual(before_hash, after_hash)

        self.assertEqual(report.status, STATUS_FAIL)
        categories = {f.category for f in report.findings}
        self.assertIn("PERCENTAGE_CONSISTENCY", categories)
        self.assertIn("SUBGROUP_SUM", categories)
        self.assertIn("CI_ORDERING", categories)
        self.assertIn("GRIM_GRANULARITY", categories)
        self.assertIn("PVALUE_RECOMPUTATION", categories)
        self.assertIn("RAW_SAMPLE_RECALC", categories)
        self.assertTrue(any(f.decision_flip for f in report.findings))
        self.assertTrue(any(f.status == STATUS_UNKNOWN for f in report.findings))
        self.assertGreater(len(report.candidate_fixes), 0)

    def test_all_cli_subcommands_and_options(self) -> None:
        def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, str(CLI_PATH), *args],
                capture_output=True,
                text=True,
                check=False,
            )

        res_ver = run_cli("--version")
        self.assertEqual(res_ver.returncode, 0)
        self.assertIn("statsane", res_ver.stdout)

        res_doc = run_cli("doctor", "--format", "json")
        self.assertEqual(res_doc.returncode, 0)
        doc_json = json.loads(res_doc.stdout)
        self.assertTrue(doc_json["pure_python_core"])

        res_clean = run_cli(
            "audit",
            str(EXAMPLES_DIR / "clean_results.csv"),
            "--rules",
            str(EXAMPLES_DIR / "rules.json"),
            "--quiet",
        )
        self.assertEqual(res_clean.returncode, 0)
        self.assertIn("PASS", res_clean.stdout)

        # Warning + --fail-on-warn exit code check
        res_warn_ok = run_cli("grim", "--mean", "3.13", "--n", "8", "--rounding", "half-even")
        self.assertEqual(res_warn_ok.returncode, 0)
        res_warn_fail = run_cli("grim", "--mean", "3.13", "--n", "8", "--rounding", "half-even", "--fail-on-warn")
        self.assertEqual(res_warn_fail.returncode, 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            html_out = tmp_p / "ledger.html"
            cand_out = tmp_p / "candidates.json"
            cfg_path = tmp_p / "cfg.json"
            cfg_path.write_text(json.dumps({"alpha": 0.05, "rounding": "half-even", "verbose": True}), encoding="utf-8")

            res_demo = run_cli(
                "demo",
                "--config",
                str(cfg_path),
                "--format",
                "html",
                "--output",
                str(html_out),
                "--candidate-output",
                str(cand_out),
            )
            self.assertEqual(res_demo.returncode, 1)
            self.assertTrue(html_out.is_file())
            self.assertTrue(cand_out.is_file())
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("Statistical Sanity Ledger", html_text)
            self.assertIn("ALPHA FLIP", html_text)

            # Dry-run should not write output file
            dry_out = tmp_p / "should_not_exist.md"
            res_dry = run_cli(
                "check-text",
                str(EXAMPLES_DIR / "manuscript_stats.md"),
                "--format",
                "markdown",
                "--output",
                str(dry_out),
                "--dry-run",
            )
            self.assertEqual(res_dry.returncode, 1)
            self.assertFalse(dry_out.exists())

            # Recompute subcommand
            res_rec = run_cli("recompute", "--test", "t", "--stat", "1.96", "--df", "1000", "--tails", "one", "--reported-p", "0.025")
            self.assertEqual(res_rec.returncode, 0)

            # install-host subcommand
            ws = tmp_p / "ws"
            ws.mkdir()
            res_inst = run_cli("install-host", "antigravity", "--workspace", str(ws))
            self.assertEqual(res_inst.returncode, 0)
            self.assertTrue((ws / ".agent" / "skills" / "statsane" / "SKILL.md").is_file())


ADJ_HEADER = "row_id,family,raw_p,p_adj,method\n"


def _write_table(directory: Path, body: str, header: str = ADJ_HEADER, name: str = "results.csv") -> Path:
    path = directory / name
    path.write_text(header + body, encoding="utf-8")
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CLI_PATH), *args], capture_output=True, text=True, check=False)


class TestAdjustmentAuditFlow(unittest.TestCase):
    """Bonferroni, Holm and BH checks reached through audit_target, the CLI and the report formats."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _audit(self, body: str, **kw):
        return statsane.audit_target(_write_table(self.dir, body), **kw)

    def test_normalise_method(self) -> None:
        self.assertEqual(normalise_method("Benjamini-Hochberg"), "bh")
        self.assertEqual(normalise_method("FDR"), "bh")
        self.assertEqual(normalise_method("Holm-Bonferroni"), "holm")
        self.assertIsNone(normalise_method(" "))
        with self.assertRaises(ValueError):
            normalise_method("sidak")

    def test_correct_bonferroni_family_passes_with_method_column(self) -> None:
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,0.001,0.003,bonferroni\nc,f1,0.5,1,bonferroni\n")
        adj = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual(adj, [])
        self.assertEqual(report.metadata["adjustment_families"][0]["status"], STATUS_PASS)
        self.assertTrue(all(any(c["rule_id"] == "STAT-ADJ-000" for c in r.checks) for r in report.row_audits))

    def test_wrong_value_that_flips_the_decision_is_a_critical_fail(self) -> None:
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.04,bonferroni\nc,f1,0.03,0.09,bonferroni\n")
        flips = [f for f in report.findings if f.decision_flip]
        self.assertEqual([f.location for f in flips], ["row 2 (b)"])
        self.assertEqual(flips[0].rule_id, "STAT-ADJ-002")
        self.assertEqual(flips[0].severity, "critical")
        self.assertEqual(report.status, STATUS_FAIL)

    def test_value_mismatch_without_flip_is_a_high_fail(self) -> None:
        report = self._audit("a,f1,0.001,0.004,bonferroni\nb,f1,0.5,1,bonferroni\nc,f1,0.6,1,bonferroni\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual([(f.rule_id, f.status, f.decision_flip) for f in found], [("STAT-ADJ-001", STATUS_FAIL, False)])

    def test_correct_value_whose_correction_changes_the_decision_is_only_a_warning(self) -> None:
        report = self._audit("a,f1,0.03,0.09,bonferroni\nb,f1,0.5,1,bonferroni\nc,f1,0.7,1,bonferroni\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual([(f.rule_id, f.status, f.decision_flip) for f in found], [("STAT-ADJ-006", STATUS_WARNING, False)])
        self.assertEqual(report.status, STATUS_WARNING)

    def test_families_are_checked_separately(self) -> None:
        body = "a,f1,0.01,0.02,holm\nb,f1,0.04,0.04,holm\nc,f2,0.01,0.01,holm\n"
        report = self._audit(body)
        # f1 has two tests, f2 one: Holm 0.01 -> 0.02, 0.04 -> 0.04; f2 stays 0.01.
        self.assertEqual([f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], [])
        self.assertEqual({s["family"] for s in report.metadata["adjustment_families"]}, {"f1", "f2"})

    def test_method_option_overrides_the_method_column(self) -> None:
        body = "a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.06,bonferroni\nc,f1,0.03,0.09,bonferroni\n"
        report = self._audit(body, adjustment_method="holm")
        self.assertTrue(any(f.rule_id in ("STAT-ADJ-001", "STAT-ADJ-002") for f in report.findings))

    def test_mixed_method_column_warns_instead_of_falling_back_to_diagnosis(self) -> None:
        # Changed with the PR #6 review of 2026-12-18: a mixed column used to fall back to diagnosis and could PASS.
        # Every row here matches its own label, so the only finding is the conflict itself.
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.04,holm\nc,f1,0.03,0.03,bh\n")
        family = report.metadata["adjustment_families"][0]
        self.assertEqual(family["declared_methods"], ["bh", "bonferroni", "holm"])
        self.assertEqual(family["status"], STATUS_WARNING)
        self.assertEqual([f.rule_id for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], ["STAT-ADJ-007"])

    def test_unadjusted_values_labelled_as_corrected_fail_in_diagnosis(self) -> None:
        report = self._audit("a,f1,0.01,0.01,\nb,f1,0.02,0.02,\nc,f1,0.03,0.03,\n")
        self.assertEqual([f.rule_id for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], ["STAT-ADJ-003"])

    def test_values_no_procedure_reproduces_warn(self) -> None:
        report = self._audit("a,f1,0.01,0.2,\nb,f1,0.02,0.3,\nc,f1,0.03,0.4,\n")
        self.assertEqual([f.rule_id for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], ["STAT-ADJ-004"])

    def test_diagnosis_reports_matching_procedures_and_flags_the_alpha_flips(self) -> None:
        # Reproduced by Bonferroni only. Rows b (0.02 -> 0.06) and c (0.03 -> 0.09) cross alpha=0.05, so the
        # inferred match is a WARNING, not a silent PASS (review 6403743132 on PR #6).
        report = self._audit("a,f1,0.01,0.03,\nb,f1,0.02,0.06,\nc,f1,0.03,0.09,\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual([(f.rule_id, f.status, f.location, f.decision_flip) for f in found],
                         [("STAT-ADJ-006", STATUS_WARNING, "row 2 (b)", False),
                          ("STAT-ADJ-006", STATUS_WARNING, "row 3 (c)", False)])
        self.assertTrue(all("inferred" in f.message and "Bonferroni" in f.message for f in found))
        family = report.metadata["adjustment_families"][0]
        self.assertTrue(family["diagnosis"]["bonferroni"])
        self.assertEqual(family["status"], STATUS_WARNING)
        self.assertEqual(report.status, STATUS_WARNING)
        by_row = {r.row_index: [c["rule_id"] for c in r.checks if c["category"] == "MULTIPLE_TESTING_ADJUSTMENT"]
                  for r in report.row_audits}
        self.assertEqual(sorted(by_row.values()), [["STAT-ADJ-000"], ["STAT-ADJ-006"], ["STAT-ADJ-006"]])

    def test_inferred_holm_family_that_crosses_alpha_warns_like_the_explicit_method(self) -> None:
        # Holm gives 0.06 for all three rows; every raw p is below 0.05, so every decision flips.
        body = "a,f1,0.02,0.06,\nb,f1,0.03,0.06,\nc,f1,0.04,0.06,\n"
        inferred = self._audit(body)
        explicit = self._audit(body, adjustment_method="holm")
        key = lambda r: sorted((f.rule_id, f.status, f.location) for f in r.findings  # noqa: E731
                               if f.category == "MULTIPLE_TESTING_ADJUSTMENT")
        self.assertEqual(len(key(inferred)), 3)
        self.assertEqual(key(inferred), key(explicit))
        self.assertTrue(inferred.metadata["adjustment_families"][0]["diagnosis"]["holm"])
        self.assertEqual(inferred.status, STATUS_WARNING)

    def test_inferred_family_without_a_flip_still_passes(self) -> None:
        report = self._audit("a,f1,0.001,0.003,\nb,f1,0.5,1,\nc,f1,0.7,1,\n")
        self.assertEqual([f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], [])
        self.assertEqual(report.metadata["adjustment_families"][0]["status"], STATUS_PASS)

    def test_inferred_methods_disagree_near_alpha(self) -> None:
        # Holm gives .05 and BH gives .0499 for both rows. Both match within tolerance.
        report = self._audit("a,f1,0.025,0.05,\nb,f1,0.0499,0.05,\n")
        flips = [f for f in report.findings if f.rule_id == "STAT-ADJ-006"]
        self.assertEqual(len(flips), 2)
        for finding in flips:
            self.assertIn("Possible", finding.title)
            self.assertIn("Holm", finding.message)
            self.assertIn("Benjamini-Hochberg", finding.message)
            self.assertIn("Confirm", finding.fix)

    def test_inferred_flip_follows_the_alpha_option(self) -> None:
        raw, adj = ["0.02", "0.03", "0.04"], ["0.06", "0.06", "0.06"]
        _, found, summary = audit_family(["a", "b", "c"], raw, adj, method=None, alpha=0.05)
        self.assertEqual([f.rule_id for f in found], ["STAT-ADJ-006"] * 3)
        self.assertEqual(summary["status"], STATUS_WARNING)
        _, none, summary = audit_family(["a", "b", "c"], raw, adj, method=None, alpha=0.10)
        self.assertEqual(none, [])
        self.assertEqual(summary["status"], STATUS_PASS)

    def test_inferred_flip_is_strict_at_alpha(self) -> None:
        # Raw p equal to alpha is not significant (strict p < alpha), so 0.05 -> 0.15 is not a flip.
        _, found, _ = audit_family(["a", "b", "c"], ["0.05", "0.5", "0.7"], ["0.15", "1", "1"], method=None, alpha=0.05)
        self.assertEqual(found, [])

    def test_adjust_subcommand_without_a_method_reports_the_inferred_flip(self) -> None:
        proc = _run_cli("adjust", "--raw-p", "0.02", "0.03", "0.04", "--reported-adj", "0.06", "0.06", "0.06", "-f", "json")
        data = json.loads(proc.stdout)
        self.assertEqual([f["rule_id"] for f in data["findings"]], ["STAT-ADJ-006"] * 3, proc.stdout + proc.stderr)
        self.assertEqual(data["status"], "WARNING")

    def test_conflicting_method_labels_are_flagged_and_each_row_is_checked_by_its_own_label(self) -> None:
        # Review on PR #6: labels bh, bonferroni, bh with raw .01 .02 .03 and adjusted .03 .03 .03 used to PASS.
        # BH gives .03 for all three rows, Bonferroni gives .06 for row b, which crosses alpha=0.05.
        report = self._audit("a,f1,0.01,0.03,bh\nb,f1,0.02,0.03,bonferroni\nc,f1,0.03,0.03,bh\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual([(f.rule_id, f.status, f.location) for f in found],
                         [("STAT-ADJ-002", STATUS_FAIL, "row 2 (b)"), ("STAT-ADJ-007", STATUS_WARNING, "f1")])
        self.assertIn("0.06", found[0].expected.replace("0.060000", "0.06"))
        self.assertTrue(found[0].decision_flip)
        self.assertIn("Benjamini-Hochberg", found[1].message)
        self.assertIn("Bonferroni", found[1].message)
        family = report.metadata["adjustment_families"][0]
        self.assertEqual(family["status"], STATUS_FAIL)
        self.assertEqual(family["declared_methods"], ["bh", "bonferroni"])
        self.assertEqual(report.status, STATUS_FAIL)
        for row in report.row_audits:
            self.assertIn("STAT-ADJ-007", [c["rule_id"] for c in row.checks])

    def test_conflicting_labels_warn_even_when_every_row_matches_its_own_label(self) -> None:
        # Raw .01 .02 .03: Bonferroni .03 .06 .09 and BH .03 .03 .03. Row a is labelled Bonferroni, rows b and c BH.
        # Each row matches its own label, but one family cannot use two procedures, so the result is a WARNING.
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.03,bh\nc,f1,0.03,0.03,bh\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertEqual([(f.rule_id, f.status) for f in found], [("STAT-ADJ-007", STATUS_WARNING)])
        self.assertEqual(report.metadata["adjustment_families"][0]["status"], STATUS_WARNING)

    def test_single_declared_label_is_unchanged_by_the_conflict_check(self) -> None:
        # Blank cells next to one label do not conflict; the family is checked by that label as before.
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.04,\nc,f1,0.03,0.09,bonferroni\n")
        found = [f for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"]
        self.assertNotIn("STAT-ADJ-007", [f.rule_id for f in found])

    def test_conflicting_labels_are_judged_per_family(self) -> None:
        # f1 declares one method and f2 two, so only f2 gets the conflict warning.
        body = ("a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.06,bonferroni\nc,f1,0.03,0.09,bonferroni\n"
                "d,f2,0.01,0.03,bh\ne,f2,0.02,0.03,holm\nf,f2,0.03,0.03,bh\n")
        report = self._audit(body)
        conflicts = [f for f in report.findings if f.rule_id == "STAT-ADJ-007"]
        self.assertEqual([f.location for f in conflicts], ["f2"])

    def test_explicit_method_overrides_conflicting_labels(self) -> None:
        # A method named on the command line or in the rules is the stated procedure; labels are not consulted.
        report = self._audit("a,f1,0.01,0.03,bh\nb,f1,0.02,0.04,bonferroni\nc,f1,0.03,0.09,bh\n", adjustment_method="bonferroni")
        self.assertNotIn("STAT-ADJ-007", [f.rule_id for f in report.findings])

    def test_incomplete_family_is_unknown_and_not_partially_checked(self) -> None:
        report = self._audit("a,f1,0.01,0.03,bonferroni\nb,f1,NA,0.06,bonferroni\nc,f1,0.03,0.09,bonferroni\n")
        self.assertEqual([f.rule_id for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], ["STAT-ADJ-005"])

    def test_single_row_family_without_method_is_not_run(self) -> None:
        report = self._audit("a,f1,0.01,0.01,\n")
        self.assertEqual(report.metadata["adjustment_families"][0]["status"], "NOT_RUN")

    def test_table_without_adjustment_columns_is_untouched(self) -> None:
        by_row, findings, summaries = audit_table_adjustments([{"row_id": "a", "p": "0.01"}], ["row 1"], {}, alpha=0.05)
        self.assertEqual((by_row, findings, summaries), ({}, [], []))
        clean = statsane.audit_target(EXAMPLES_DIR / "clean_results.csv")
        self.assertNotIn("adjustment_families", clean.metadata)
        self.assertNotIn("MULTIPLE_TESTING_ADJUSTMENT", {f.category for f in clean.findings})

    def test_existing_fixture_is_unchanged_by_the_new_check(self) -> None:
        report = statsane.audit_target(EXAMPLES_DIR)
        self.assertNotIn("MULTIPLE_TESTING_ADJUSTMENT", {f.category for f in report.findings})
        self.assertNotIn("adjustment_families", report.metadata)

    def test_rules_file_maps_columns_and_method(self) -> None:
        _write_table(self.dir, "a,f1,0.01,0.03\nb,f1,0.02,0.04\nc,f1,0.03,0.09\n", header="row_id,family,p_orig,p_corr\n")
        rules = self.dir / "rules.json"
        rules.write_text(json.dumps({"adjustment": {"raw": "p_orig", "adjusted": "p_corr", "method": "bonferroni"}}))
        report = statsane.audit_target(self.dir, rules_path=rules)
        self.assertTrue(any(f.decision_flip and f.rule_id == "STAT-ADJ-002" for f in report.findings))

    def test_tolerance_option(self) -> None:
        body = "a,f1,0.01,0.0312,bonferroni\nb,f1,0.5,1,bonferroni\nc,f1,0.6,1,bonferroni\n"
        self.assertTrue(any(f.rule_id == "STAT-ADJ-001" for f in self._audit(body).findings))
        loose = self._audit(body, adjustment_tol="0.002")
        self.assertEqual([f for f in loose.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], [])

    # B95-QC-1516: a requested check must never pass silently

    def test_p_value_column_is_the_raw_column_when_unambiguous(self) -> None:
        path = _write_table(self.dir, "a,0.01,0.01\nb,0.04,0.04\n", header="row_id,p_value,p_adj\n")
        for fmt in ("json", "terminal"):
            proc = _run_cli("audit", str(path), "--adjustment-method", "bonferroni", "--format", fmt)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        data = json.loads(_run_cli("audit", str(path), "--adjustment-method", "bonferroni", "-f", "json").stdout)
        self.assertEqual(data["status"], "FAIL")
        self.assertIn("STAT-ADJ-001", {f["rule_id"] for f in data["findings"]})

    def test_same_table_with_raw_p_header_gives_the_same_findings(self) -> None:
        a = _write_table(self.dir, "a,0.01,0.01\nb,0.04,0.04\n", header="row_id,raw_p,p_adj\n", name="a.csv")
        b = _write_table(self.dir, "a,0.01,0.01\nb,0.04,0.04\n", header="row_id,p_value,p_adj\n", name="b.csv")
        key = lambda path: sorted(  # noqa: E731
            (f.rule_id, f.status) for f in statsane.audit_target(path, adjustment_method="bonferroni").findings
        )
        self.assertEqual(key(a), key(b))
        self.assertTrue(key(a))

    def test_reported_p_and_p_aliases_work_alone(self) -> None:
        for col in ("reported_p", "p"):
            path = _write_table(self.dir, "a,0.01,0.01\nb,0.04,0.04\n", header=f"row_id,{col},p_adj\n", name=f"{col}.csv")
            report = statsane.audit_target(path, adjustment_method="bonferroni")
            self.assertIn("STAT-ADJ-001", {f.rule_id for f in report.findings}, col)

    def test_ambiguous_raw_aliases_fail_when_a_method_is_requested(self) -> None:
        path = _write_table(self.dir, "a,0.01,0.01,0.01\nb,0.04,0.04,0.04\n", header="row_id,p_value,p,p_adj\n")
        report = statsane.audit_target(path, adjustment_method="holm")
        self.assertEqual([(f.rule_id, f.status) for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"],
                         [("STAT-ADJ-007", STATUS_FAIL)])
        self.assertEqual(_run_cli("audit", str(path), "--adjustment-method", "holm").returncode, 1)
        quiet = statsane.audit_target(path)
        self.assertNotIn("MULTIPLE_TESTING_ADJUSTMENT", {f.category for f in quiet.findings})

    def test_rules_can_resolve_an_ambiguous_raw_column(self) -> None:
        _write_table(self.dir, "a,0.01,0.01,0.5\nb,0.04,0.04,0.5\n", header="row_id,p_value,p,p_adj\n")
        rules = self.dir / "rules.json"
        rules.write_text(json.dumps({"adjustment": {"raw": "p_value", "method": "bonferroni"}}))
        report = statsane.audit_target(self.dir, rules_path=rules)
        self.assertIn("STAT-ADJ-001", {f.rule_id for f in report.findings})

    def test_requested_method_without_adjusted_column_fails_not_passes(self) -> None:
        path = _write_table(self.dir, "a,0.01\nb,0.04\n", header="row_id,p_value\n")
        report = statsane.audit_target(path, adjustment_method="bonferroni")
        self.assertEqual([(f.rule_id, f.status) for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"],
                         [("STAT-ADJ-007", STATUS_FAIL)])
        self.assertEqual(report.status, STATUS_FAIL)
        self.assertEqual(_run_cli("audit", str(path), "--adjustment-method", "bonferroni", "-f", "json").returncode, 1)
        self.assertEqual(_run_cli("audit", str(path), "-f", "json").returncode, 0)

    def test_requested_method_with_unreadable_cells_fails(self) -> None:
        path = _write_table(self.dir, "a,<0.001,0.003\nb,0.04,0.12\n", header="row_id,raw_p,p_adj\n")
        report = statsane.audit_target(path, adjustment_method="bonferroni")
        self.assertEqual([(f.rule_id, f.status) for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"],
                         [("STAT-ADJ-005", STATUS_FAIL)])
        self.assertEqual(report.status, STATUS_FAIL)

    def test_requested_method_on_an_empty_table_fails(self) -> None:
        path = _write_table(self.dir, "", header="row_id,raw_p,p_adj\n")
        report = statsane.audit_target(path, adjustment_method="bonferroni")
        self.assertIn("STAT-ADJ-007", {f.rule_id for f in report.findings})
        self.assertEqual(report.status, STATUS_FAIL)
        self.assertEqual(report.summary_counts["fail"], 1)
        cli = _run_cli("audit", str(path), "--adjustment-method", "bonferroni", "-f", "json")
        self.assertEqual(cli.returncode, 1)
        self.assertEqual(json.loads(cli.stdout)["status"], STATUS_FAIL)

    def test_tolerance_cannot_hide_a_wrong_adjusted_decision(self) -> None:
        for raw, reported in [("0.025", "0.0499"), ("0.02495", "0.05")]:
            for method in ("bonferroni", None):
                with self.subTest(raw=raw, method=method):
                    path = _write_table(self.dir, f"a,{raw},{reported}\nb,0.3,0.6\n", header="row_id,raw_p,p_adj\n")
                    report = statsane.audit_target(path, adjustment_method=method)
                    self.assertEqual(report.status, STATUS_FAIL)
                    errors = [f for f in report.findings if f.rule_id == "STAT-ADJ-002"]
                    self.assertEqual(len(errors), 1)
                    self.assertTrue(errors[0].decision_flip)
                    flags = ["--adjustment-method", method] if method else []
                    cli = _run_cli("audit", str(path), *flags, "-f", "json")
                    self.assertEqual(cli.returncode, 1)
                    self.assertEqual(json.loads(cli.stdout)["status"], STATUS_FAIL)

    def test_inferred_wrong_decision_outweighs_an_ordinary_flip(self) -> None:
        report = self._audit("a,f1,0.025,0.0499,\nb,f1,0.04,0.08,\n")
        self.assertEqual(report.metadata["adjustment_families"][0]["status"], STATUS_FAIL)
        self.assertEqual(report.status, STATUS_FAIL)
        self.assertEqual(sorted(f.rule_id for f in report.findings), ["STAT-ADJ-002", "STAT-ADJ-006"])

    def test_tolerance_still_applies_on_same_side_of_alpha(self) -> None:
        path = _write_table(self.dir, "a,0.02,0.0401\nb,0.3,0.6\n", header="row_id,raw_p,p_adj\n")
        self.assertEqual(statsane.audit_target(path, adjustment_method="bonferroni").status, STATUS_PASS)

    def test_p_value_alias_without_a_method_is_diagnosed_not_ignored(self) -> None:
        path = _write_table(self.dir, "a,0.01,0.01\nb,0.04,0.04\n", header="row_id,p_value,p_adj\n")
        report = statsane.audit_target(path)
        self.assertEqual([f.rule_id for f in report.findings if f.category == "MULTIPLE_TESTING_ADJUSTMENT"], ["STAT-ADJ-003"])

    def test_audit_family_rejects_nothing_silently_on_empty(self) -> None:
        checks, findings, summary = audit_family([], [], [], method="holm", alpha=0.05)
        self.assertEqual((checks, findings), ([], []))
        _, findings, _ = audit_family([], [], [], method="holm", alpha=0.05, explicit=True)
        self.assertEqual([f.rule_id for f in findings], ["STAT-ADJ-007"])

    # CLI and report formats

    def test_audit_cli_reports_adjustment_findings_in_every_format(self) -> None:
        path = _write_table(self.dir, "a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.04,bonferroni\nc,f1,0.03,0.09,bonferroni\n")
        text = _run_cli("audit", str(path))
        self.assertEqual(text.returncode, 1, text.stdout + text.stderr)
        self.assertIn("STAT-ADJ-002", text.stdout)
        data = json.loads(_run_cli("audit", str(path), "-f", "json").stdout)
        self.assertIn("MULTIPLE_TESTING_ADJUSTMENT", {f["category"] for f in data["findings"]})
        self.assertEqual(data["metadata"]["adjustment_families"][0]["family"], "f1")
        md = _run_cli("audit", str(path), "-f", "markdown").stdout
        self.assertIn("STAT-ADJ-002", md)
        html = _run_cli("audit", str(path), "-f", "html").stdout
        self.assertIn("STAT-ADJ-002", html)

    def test_audit_cli_method_flag_and_candidate_output_untouched(self) -> None:
        path = _write_table(self.dir, "a,f1,0.01,0.03,bonferroni\nb,f1,0.02,0.06,bonferroni\nc,f1,0.03,0.09,bonferroni\n")
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(_run_cli("audit", str(path)).returncode, 0)
        proc = _run_cli("audit", str(path), "--adjustment-method", "bh", "--alpha", "0.05")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_audit_cli_defaults_unchanged_without_adjustment_columns(self) -> None:
        proc = _run_cli("audit", str(EXAMPLES_DIR / "clean_results.csv"), "-f", "json")
        self.assertIn(proc.returncode, (0, 1), proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertNotIn("adjustment_families", data["metadata"])
        self.assertNotIn("MULTIPLE_TESTING_ADJUSTMENT", {f["category"] for f in data["findings"]})

    def test_adjust_subcommand(self) -> None:
        ok = _run_cli("adjust", "--adjustment-method", "holm", "--raw-p", "0.01", "0.04", "0.03",
                      "--reported-adj", "0.03", "0.06", "0.06")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        bad = _run_cli("adjust", "--adjustment-method", "bonferroni", "--raw-p", "0.01", "0.02", "0.03",
                       "--reported-adj", "0.03", "0.04", "0.09", "-f", "json")
        self.assertEqual(bad.returncode, 1)
        findings = json.loads(bad.stdout)["findings"]
        self.assertEqual([(f["rule_id"], f["decision_flip"]) for f in findings], [("STAT-ADJ-002", True), ("STAT-ADJ-006", False)])

    def test_adjust_subcommand_diagnoses_without_a_method(self) -> None:
        proc = _run_cli("adjust", "--raw-p", "0.01", "0.02", "--reported-adj", "0.01", "0.02", "-f", "json")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["findings"][0]["rule_id"], "STAT-ADJ-003")

    def test_adjust_subcommand_input_errors(self) -> None:
        mismatch = _run_cli("adjust", "--raw-p", "0.01", "0.02", "--reported-adj", "0.01")
        self.assertEqual(mismatch.returncode, 2, mismatch.stdout + mismatch.stderr)
        out_of_range = _run_cli("adjust", "--adjustment-method", "holm", "--raw-p", "1.5", "--reported-adj", "1")
        self.assertEqual(out_of_range.returncode, 1, out_of_range.stdout + out_of_range.stderr)
        self.assertEqual(_run_cli("adjust", "--raw-p", "0.01").returncode, 2)


if __name__ == "__main__":
    unittest.main()

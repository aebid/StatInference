#!/usr/bin/env python3
"""The datacard maker reports every shape variation it replaces by the nominal.

resolveOrRaiseNegativeBins puts the nominal shape in place of a variation that cannot be made
into a valid histogram (negative bins beyond the process's tolerance, or a zero or negative
integral). Each case must be printed and listed in nominal_fallbacks.json next to the datacards,
once, with the reason; a variation that is accepted must not be listed, and the shapes that
enter the card must not change.

Synthetic inputs, one per reason. The signal sits in bin 3, so that is the only signal bin
(signalFractionForRelevantBins 0.2). TT tolerates negative bins within 2 sigma.

Needs ROOT: run inside an analysis environment (source env.sh).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import pytest

pytestmark = pytest.mark.needs_root

statinference_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
checkout_parent = os.path.dirname(statinference_repo)

CARD = """
analysis: test
type: resonant
model:
  parameters: [ MX ]
  param_dependent_bkg: true
  input_file_pattern: ${ERA}_${MX}.root
signalFractionForRelevantBins: 0.2
eras: [ Run3_Early ]
era_groups:
  Run3_Early: [ Run3_2022, Run3_2023 ]
channels: [ eE ]
categories: [ SR ]
processes:
  - process: data_obs
    is_data: true
    is_asimov_data: true
  - process: Signal_${MX}
    param_values: [ 300 ]
    is_signal: true
  - process: TT
    allow_negative_bins_within_error: true
    max_n_sigma_for_negative_bins: 2
  - process: VV
    allow_zero_integral: true
uncertainties:
  - name: u_ok
    type: shape
  - name: u_zero
    type: shape
  - name: u_negint
    type: shape
  - name: u_sigbin
    type: shape
  - name: u_nsigma
    type: shape
  - name: u_2023
    type: shape
    eras: [ Run3_2023 ]
"""

CHILD = """
import importlib.util, json, os, sys
from unittest import mock
sys.path.insert(0, sys.argv[1])
import ROOT
if importlib.util.find_spec("CombineHarvester") is None:
    for name in ("CombineHarvester", "CombineHarvester.CombineTools", "CombineHarvester.CombineTools.ch"):
        sys.modules[name] = mock.MagicMock()
from StatInference.dc_make.maker import DatacardMaker
from StatInference.dc_make.uncertainty import UncertaintyScale

nominal = [40, 30, 20, 10]
shapes = {
    "Signal_300": ([1, 1, 16, 1], None),
    "TT": (nominal, None),
    "TT_u_ok_Up": ([44, 32, 21, 11], None),
    "TT_u_ok_Down": ([36, 28, 19, 9], None),
    "TT_u_zero_Up": ([0, 0, 0, 0], None),
    "TT_u_zero_Down": ([36, 28, 19, 9], None),
    "TT_u_negint_Up": ([-40, -30, 10, 5], None),
    "TT_u_negint_Down": ([36, 28, 19, 9], None),
    # bin 3 (signal) negative, within its error: not accepted in a signal bin
    "TT_u_sigbin_Up": ([44, 32, -1, 11], [1, 1, 2, 1]),
    "TT_u_sigbin_Down": ([36, 28, 19, 9], None),
    # bin 1 (no signal) negative by 5 sigma: beyond TT's 2 sigma
    "TT_u_nsigma_Up": ([44, 32, 21, 11], None),
    "TT_u_nsigma_Down": ([-5, 28, 19, 9], [1, 1, 1, 1]),
    # no events in the bin: recorded, without a warning
    "VV": ([0, 0, 0, 0], None),
    "VV_u_zero_Up": ([0, 0, 0, 0], None),
    "VV_u_zero_Down": ([0, 0, 0, 0], None),
}
shapes_2023 = {
    # only in the era the nuisance is scoped to; the 2022 part enters at its nominal
    "TT_u_2023_Up": ([0, 0, 0, 0], None),
    "TT_u_2023_Down": ([-200, -150, -100, -50], None),
}

def write_input(path, entries):
    f = ROOT.TFile(path, "RECREATE")
    f.mkdir("eE").mkdir("SR").cd()
    for name, (contents, errors) in entries.items():
        h = ROOT.TH1D(name, name, len(contents), 0.0, 1.0)
        for i, content in enumerate(contents, 1):
            h.SetBinContent(i, content)
            h.SetBinError(i, errors[i - 1] if errors else 0.1 * abs(content))
        h.Write()
    f.Close()

tmp, out = sys.argv[2], sys.argv[3]
write_input(os.path.join(tmp, "Run3_2022_300.root"), shapes)
write_input(os.path.join(tmp, "Run3_2023_300.root"), dict(shapes, **shapes_2023))
maker = DatacardMaker(os.path.join(tmp, "card.yaml"), tmp)
tt, signal = maker.processes["TT"], maker.processes["Signal_300"]
era, ch, cat = "Run3_2022", "eE", "SR"

# The signal shapes the negative-bin check consults, read first as createDatacards does.
maker.getShape(signal, era, ch, cat, signal.params)
maker.getShape(signal, "Run3_2023", ch, cat, signal.params)
contents = {}
for unc in ("u_ok", "u_zero", "u_negint", "u_sigbin", "u_nsigma"):
    for scale in UncertaintyScale:
        # twice: the second call must not add a second entry
        for _ in range(2):
            h = maker.getShape(tt, era, ch, cat, signal.params, unc, scale.name)
        contents[f"{unc}_{scale.name}"] = [h.GetBinContent(n) for n in range(1, 5)]
for scale in UncertaintyScale:
    for _ in range(2):
        h = maker.getShape(tt, "Run3_Early", ch, cat, signal.params, "u_2023", scale.name)
    contents[f"u_2023_meta_{scale.name}"] = [h.GetBinContent(n) for n in range(1, 5)]
vv = maker.processes["VV"]
for scale in UncertaintyScale:
    maker.getShape(vv, era, ch, cat, signal.params, "u_zero", scale.name)
maker.writeNominalFallbacks(out)
for f in maker.input_files.values():
    f.Close()
print(json.dumps(contents))
"""


class TestNominalFallbacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = cls.tmp.name
        out = os.path.join(tmp, "out")
        with open(os.path.join(tmp, "card.yaml"), "w") as f:
            f.write(CARD)
        result = subprocess.run(
            [sys.executable, "-c", CHILD, checkout_parent, tmp, out],
            capture_output=True,
            text=True,
            # FLAF's HistHelper, which the binner imports, includes its header from here
            env=dict(os.environ, ANALYSIS_PATH=checkout_parent),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        cls.stdout = result.stdout
        cls.contents = json.loads(result.stdout.strip().splitlines()[-1])
        with open(os.path.join(out, "nominal_fallbacks.json")) as f:
            cls.records = json.load(f)
        cls.by_key = {
            (r["era"], r["uncertainty"], r["direction"]): r
            for r in cls.records
            if r["process"] == "TT"
        }
        cls.empty = [r for r in cls.records if r["process"] == "VV"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_case_is_listed_once(self):
        self.assertEqual(
            sorted(self.by_key),
            sorted(
                [
                    ("Run3_2022", "u_zero", "Up"),
                    ("Run3_2022", "u_negint", "Up"),
                    ("Run3_2022", "u_sigbin", "Up"),
                    ("Run3_2022", "u_nsigma", "Down"),
                    ("Run3_Early", "u_2023", "Down"),
                ]
            ),
        )
        self.assertEqual(len(self.records), len(self.by_key) + len(self.empty))
        self.assertFalse(any(r["empty_nominal"] for r in self.by_key.values()))

    def test_a_process_without_events_is_listed_as_empty(self):
        self.assertEqual(
            sorted((r["uncertainty"], r["direction"]) for r in self.empty),
            [("u_zero", "Down"), ("u_zero", "Up")],
        )
        self.assertTrue(all(r["empty_nominal"] for r in self.empty))
        self.assertTrue(all(r["reasons"] == ["zero_integral"] for r in self.empty))

    def test_the_reasons(self):
        reasons = {k[1]: r["reasons"] for k, r in self.by_key.items()}
        self.assertEqual(reasons["u_zero"], ["zero_integral"])
        self.assertEqual(reasons["u_negint"], ["negative_integral"])
        self.assertEqual(reasons["u_sigbin"], ["negative_bin_in_signal_bins"])
        self.assertEqual(reasons["u_nsigma"], ["negative_bin_beyond_n_sigma"])
        self.assertEqual(reasons["u_2023"], ["negative_integral"])

    def test_the_record(self):
        r = self.by_key[("Run3_2022", "u_nsigma", "Down")]
        self.assertEqual(
            (r["process"], r["channel"], r["category"]), ("TT", "eE", "SR")
        )
        self.assertEqual(r["bin"], "Run3_2022_test_eE_SR")
        self.assertEqual(r["param"], "MX_300")
        self.assertEqual(r["nominal_integral"], 100)
        self.assertEqual(r["variation_integral"], 51)
        self.assertEqual(r["negative_bins"], [1])
        self.assertEqual(r["signal_bins"], [3])
        self.assertEqual(r["variation_bins"], [-5, 28, 19, 9])
        self.assertEqual(r["nominal_bins"], [40, 30, 20, 10])

    def test_a_scoped_sum_is_checked_as_the_sum(self):
        # 2022 nominal + 2023 Up (all zero) is positive: accepted, not listed
        self.assertNotIn(("Run3_Early", "u_2023", "Up"), self.by_key)
        self.assertEqual(self.contents["u_2023_meta_Up"], [40, 30, 20, 10])
        r = self.by_key[("Run3_Early", "u_2023", "Down")]
        self.assertEqual(r["variation_bins"], [-160, -120, -80, -40])

    def test_the_shapes_are_unchanged(self):
        nominal = [40, 30, 20, 10]
        for name in ("u_zero_Up", "u_negint_Up", "u_sigbin_Up", "u_nsigma_Down"):
            self.assertEqual(self.contents[name], nominal, name)
        self.assertEqual(self.contents["u_2023_meta_Down"], [80, 60, 40, 20])
        self.assertEqual(self.contents["u_ok_Up"], [44, 32, 21, 11])

    def test_a_warning_is_printed(self):
        # one per case with a non-empty nominal; none for the process without events
        self.assertEqual(self.stdout.count("is replaced by the nominal shape"), 5)
        self.assertNotIn("of VV", self.stdout)
        self.assertIn(
            "7 shape variation(s) replaced by the nominal shape (5 with a non-empty "
            "nominal, 2 of processes with no events in the bin)",
            self.stdout,
        )


if __name__ == "__main__":
    unittest.main()

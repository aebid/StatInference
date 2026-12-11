#!/usr/bin/env python3
"""Multi-value lnN uncertainties (dc_make/uncertainty.py, hasMultipleValues): each sub-entry's
scope matches as every other scope does, an exact name or a ^regex, so a per-mass signal
(GluGluToRadion_bbWW_2L_300) can be named without listing every mass. Needs the analysis
environment (ROOT, CombineHarvester)."""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from StatInference.dc_make.uncertainty import (  # noqa: E402
    MultiValueLnNUncertainty,
    Uncertainty,
    UncertaintyScale,
)

BR_HWW = {
    "name": "BR_hww",
    "type": "lnN",
    "hasMultipleValues": True,
    "value": [
        {"processes": ["^GluGluToRadion_bbWW_2L_"], "value": [-0.0144, 0.0145]},
        {"processes": ["^GluGluToRadion_bbWW_1L_"], "value": [-0.0151, 0.0152]},
    ],
}

LUMI = {
    "name": "lumi",
    "type": "lnN",
    "hasMultipleValues": True,
    "value": [
        {"eras": ["Run3_2022", "Run3_2022EE"], "value": 0.0138},
        {"eras": ["^Run3_2023"], "value": 0.0017},
    ],
}


def down_up(v):
    return v[UncertaintyScale.Down], v[UncertaintyScale.Up]


class MultiValueScope(unittest.TestCase):
    def test_regex_processes(self):
        unc = Uncertainty.fromConfig(BR_HWW)
        self.assertIsInstance(unc, MultiValueLnNUncertainty)
        get = unc.getUncertaintyForProcess
        self.assertEqual(
            down_up(get("GluGluToRadion_bbWW_2L_300", "Run3_2022")), (-0.0144, 0.0145)
        )
        self.assertEqual(
            down_up(get("GluGluToRadion_bbWW_1L_1000", "Run3_2023")), (-0.0151, 0.0152)
        )
        self.assertIsNone(get("GluGluToRadion_bbTauTau_300", "Run3_2022"))
        # a regex anchors at the start only: the pattern is a prefix
        self.assertIsNone(get("xGluGluToRadion_bbWW_2L_300", "Run3_2022"))

    def test_exact_names_unchanged(self):
        unc = Uncertainty.fromConfig(LUMI)
        get = unc.getUncertaintyForProcess
        self.assertEqual(get("TT", "Run3_2022EE"), 0.0138)
        self.assertEqual(get("TT", "Run3_2023BPix"), 0.0017)
        self.assertIsNone(get("TT", "Run3_2022E"))
        # no era given: the first entry, as before
        self.assertEqual(get("TT"), 0.0138)


if __name__ == "__main__":
    unittest.main()

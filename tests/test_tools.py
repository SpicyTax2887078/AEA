import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aea.config import load_config
from aea.data.spectral_library import SpectralLibrary
from aea.eval.evaluate import prepare, make_env
from aea.evidence.counterfactual import ConditionModel
from aea.evidence.mixture import test_mixture as check_mixture
from aea.lmm.client import QwenVLClient


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load_config("configs/smoke.yaml")
        cls.env=make_env(cls.config,prepare(cls.config),QwenVLClient(cls.config.lmm))

    def test_registry_results_and_disabled_library(self):
        env=self.env
        i,j=env.pool[:2]
        required={"tool","region_id","text","structured","images","cost","available","error"}
        for kind in env.tools.registry:
            params = {"other":j} if kind=="compare_spectra" else {}
            if kind=="test_counterfactual":
                params={"class_id":env.predictions[i],"factor":"illumination"}
            result=env.tools.execute(kind,i,**params)
            self.assertTrue(required<=set(result.serializable()))
        library = env.tools.execute("search_spectral_library", i)
        self.assertIsInstance(library.available, bool)
        if library.available:
            self.assertGreater(len(library.structured["matches"]), 0)
            self.assertLessEqual(len(library.structured["matches"]), 3)
        else:
            self.assertTrue(library.error)
        self.assertFalse(SpectralLibrary("data/spectral_library_does_not_exist", None).search(np.zeros(2))["available"])
        self.assertEqual(len(env.tools.execute("inspect_region",i).images),2)
        for key,value in env.tools.execute("analyze_bands",i).structured.items():
            if isinstance(value,(list,float)):
                self.assertTrue(np.isfinite(value).all(),key)

    def test_reference_adapters(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            wave=np.linspace(400,900,12)
            ref=np.linspace(.1,.4,12)
            np.savetxt(root/"usgs.asc",ref)
            np.savetxt(root/"wave.asc",wave/1000)
            np.savetxt(root/"eco.csv",np.column_stack((wave,100*ref)),delimiter=",")
            rows=[{"path":"usgs.asc","wavelength_file":"wave.asc","source":"USGS"},
                  {"path":"eco.csv","reflectance_unit":"percent","source":"ECOSTRESS"}]
            (root/"manifest.json").write_text(json.dumps(rows))
            matches=SpectralLibrary(folder,wave).search(ref)["matches"]
            self.assertEqual({m["source"] for m in matches},{"USGS","ECOSTRESS"})
            self.assertLess(max(m["sam"] for m in matches),1e-5)

    def test_mixture_and_condition(self):
        a,b=np.array([.1,.4,.7]),np.array([.4,.6,.2])
        mixture=check_mixture(.7*a+.3*b,{"a":a,"b":b})
        self.assertTrue(mixture["explained"])
        self.assertGreaterEqual(min(mixture["weights"].values()),0.)
        self.assertAlmostEqual(sum(mixture["weights"].values()),1.)
        conditions=ConditionModel({1:a},None,{1:[a]})
        self.assertTrue(conditions.test(.8*a,1,"illumination")["explained"])
        self.assertFalse(conditions.test(.8*a,1,"water")["available"])

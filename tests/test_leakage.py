import unittest

from aea.agent.expert import SimulatedExpert
from aea.agent.hypotheses import Action
from aea.config import load_config
from aea.eval.evaluate import make_env, prepare
from aea.eval.leakage_check import check_observation, check_prompt
from aea.lmm.client import QwenVLClient
from aea.lmm.prompts import build_hypothesis_prompt


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load_config("configs/smoke.yaml")
        cls.prepared=prepare(cls.config)

    def test_holdout_unavailable_to_policy_and_tools(self):
        cfg,d=self.config,self.prepared
        env=make_env(cfg,d,QwenVLClient(cfg.lmm))
        check_observation(env.observe())
        self.assertFalse(hasattr(env.config,"data"))
        holdout=d.dataset.test[0]
        self.assertFalse(env.tools.execute("extract_spectrum",holdout).available)
        self.assertFalse(env.expert.query("label",holdout).available)
        with self.assertRaises(ValueError):
            env.step(Action("label",holdout,cost=1.))

    def test_hidden_names_are_not_in_model_prompt(self):
        cfg,d=self.config,self.prepared
        d.names[4]="a_hidden_unrevealed_crop"
        env=make_env(cfg,d,QwenVLClient(cfg.lmm))
        i=env.pool[0]
        evidence=env.builder.build(i,env.scores(i),[])
        prompt=build_hypothesis_prompt(evidence,list(env.known_names.values()),[])
        self.assertEqual(check_prompt(prompt,[d.names[4]]),[])
        with self.assertRaises(ValueError):
            check_observation({"payload":{"test_truth":[4]}})

    def test_budgeted_oracle_masks_next_request(self):
        expert=SimulatedExpert({1:4,2:4},1,{"label":1.,"relation":2.,"attribute":1.},[1,2])
        self.assertFalse(expert.query("relation",1,2).available)
        self.assertTrue(expert.query("label",1).available)
        self.assertFalse(expert.query("label",2).available)
        self.assertEqual(expert.remaining,0.)
        self.assertEqual(len(expert.history),1)

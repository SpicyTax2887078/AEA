import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from aea.config import load_config
from aea.eval.evaluate import execute_run
from aea.lmm.client import QwenVLClient
from aea.lmm.parser import parse_hypotheses
from aea.rl.train import train


class SmokeTests(unittest.TestCase):
    def test_mock_episode_emits_trace_and_map(self):
        cfg=load_config("configs/smoke.yaml")
        cfg.lmm.log=True
        with tempfile.TemporaryDirectory() as tmp:
            metrics,summary=execute_run(cfg,tmp)
            self.assertLessEqual(summary["expert_cost"],cfg.agent.budget)
            self.assertGreater(summary["expert_queries"],0)
            self.assertGreater(summary["tool_calls"],0)
            self.assertEqual(metrics["k_true"],2)
            for name in ("trajectory.jsonl","summary.json","metrics.json","classification_map.npz","lmm.jsonl"):
                self.assertGreater((Path(tmp)/name).stat().st_size,0)
            trajectory=[json.loads(row) for row in (Path(tmp)/"trajectory.jsonl").read_text().splitlines()]
            self.assertTrue(any(row["evidence_package"] for row in trajectory))
            self.assertTrue(all(row["reward"]==0. for row in trajectory))

    def test_stitched_only_selects_labels_and_accounts_for_tools(self):
        cfg=load_config("configs/smoke.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            _,summary=execute_run(cfg,tmp,"stitched")
            trajectory=[json.loads(row) for row in (Path(tmp)/"trajectory.jsonl").read_text().splitlines()]
            self.assertTrue({row["action"]["type"] for row in trajectory}<={"label","stop"})
            self.assertGreater(summary["tool_cost"],0.)

    def test_checkpoint_trains_and_refuses_same_scene(self):
        cfg=load_config("configs/smoke.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/"q.npz"
            network=train(cfg,cfg,checkpoint,episodes=3)
            self.assertGreater(network.updates,0)
            target=replace(cfg,agent=replace(cfg.agent,policy="rl"))
            execute_run(target,Path(tmp)/"holdout",checkpoint=checkpoint)
            with self.assertRaisesRegex(ValueError,"trained on this target"):
                execute_run(replace(target,seed=143),Path(tmp)/"bad",checkpoint=checkpoint)

    def test_parser_tolerates_markdown_and_malformed_output(self):
        row='prefix ```json\n[{"region_id":6,"hypothesis_type":"shift","confidence":0.8,"suggested_tools":["test_counterfactual"]}]\n```'
        self.assertEqual(parse_hypotheses(row,6).hypotheses[0].type,"shift")
        self.assertEqual(parse_hypotheses("broken",6).hypotheses[0].type,"unresolved")

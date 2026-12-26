import unittest

import numpy as np

from aea.agent.belief import BeliefState
from aea.agent.expert import ExpertAnswer
from aea.agent.hypotheses import Hypothesis, HypothesisSet
from aea.agent.memory import CategoryMemory
from aea.evidence.tools import ToolResult


class BeliefTests(unittest.TestCase):
    def test_anchors_survive_semantic_hypotheses_and_tool_results(self):
        state=BeliefState()
        state.register(1,.7,.5)
        state.update_with_expert(ExpertAnswer("label",1,label=2,available=True),{2})
        state.update_semantic(HypothesisSet(1,[Hypothesis(1,"new",confidence=1)]))
        state.update_with_tool(ToolResult("test_mixture",1,structured={"explained":True}))
        np.testing.assert_array_equal(state.weights[1],[1,0,0,0,0])
        self.assertEqual(state.anchors[1],2)

    def test_weights_normalized(self):
        state=BeliefState()
        state.register(0,.8,.4)
        state.update_semantic(HypothesisSet(0,[Hypothesis(0,"shift",confidence=.9)]))
        state.update_with_tool(ToolResult("test_counterfactual",0,structured={"explained":True}))
        self.assertAlmostEqual(state.weights[0].sum(),1.)

    def test_relationships_constrain_later_structural_updates(self):
        array={i:np.array([i,1.]) for i in range(4)}
        memory=CategoryMemory(array,array,{1,2},42)
        memory.assignments={0:"u:4",1:"u:4",2:"u:5",3:"u:6"}
        memory.expert_update(ExpertAnswer("relation",0,1,relation="same",available=True))
        memory.expert_update(ExpertAnswer("relation",0,2,relation="different",available=True))
        memory.expert_update(ExpertAnswer("label",1,label=1,available=True))
        self.assertEqual(memory.assignments[0],memory.assignments[1])
        self.assertFalse(memory.merge(0,2))
        self.assertFalse(memory.move({0},"k:2"))

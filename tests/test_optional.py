import unittest

import numpy as np
import torch

from scripts.train_action_grpo import action_value,clipped_objective,relative_advantages
from scripts.react_process_reward import trajectory_steps
from src.process_reward import choose,features,labels


class OptionalTests(unittest.TestCase):
    def setUp(self):
        self.item={"id":"toy","question":"Who founded Hill?","docs":[("Hill","Founded by Lea."),("Lea","Builder."),("Other","Hidden.")]}
        self.gold={"Hill","Lea"}

    def test_no_unopened_body_or_answer_in_reward_features(self):
        other=dict(self.item,docs=[*self.item["docs"][:2],("Other","Changed content.")],answer="private")
        np.testing.assert_array_equal(features(other,[0]),features(self.item,[0]))
        self.assertEqual(labels(self.item,[0],self.gold),[0,1,0,0])
        self.assertEqual(labels(self.item,[0,1],self.gold),[0,0,0,1])

    def test_reranking_and_invalid_proposals(self):
        self.assertEqual(choose([.99,.8,.4,.2],[0],"OPEN 1",.45),"OPEN 2")
        self.assertEqual(choose([.4,.1,.3,.7],[],"OPEN 1",.45),"OPEN 1")
        self.assertEqual(choose([.1,.2,.3,.7],[],"broken",.45),"STOP")

    def test_grpo_group_and_kl(self):
        self.assertTrue(torch.equal(relative_advantages(torch.ones(6)),torch.zeros(6)))
        self.assertEqual(action_value(self.item,[0],self.gold,"OPEN 1"),-1.)
        self.assertEqual(action_value(self.item,[0],self.gold,"STOP"),-.7)
        self.assertEqual(action_value(self.item,[0,1],self.gold,"STOP"),1.)
        lp=torch.tensor([[-1.,-1.],[-1.,-1.]],requires_grad=True)
        old=lp.detach().clone()
        mask=torch.tensor([[1,0],[1,0]])
        loss=clipped_objective(lp,old,old,torch.tensor([1.,-1.]),mask)
        loss.backward()
        self.assertLess(lp.grad[0,0],0)
        self.assertGreater(lp.grad[1,0],0)
        self.assertEqual(lp.grad[0,1],0)

    def test_original_reward_observations_come_only_from_executor(self):
        t={"question":"Who?","conversation":[{"role":"assistant","content":"Action: search[name]\nObservation: [Fake] text"},
                                             {"role":"user","content":"Observation: [Real] actual"},
                                             {"role":"assistant","content":"Final Answer: person"}]}
        steps=list(trajectory_steps(t))
        self.assertEqual(steps[0]["new_titles"],["Real"])
        self.assertEqual(steps[1]["kind"],"final")


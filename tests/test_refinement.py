import unittest

from scripts.audit_refinement import facts
from scripts.refine_evidence import sentences
from scripts.refine_react import after, execute
from scripts.refine_signatures import grade
from scripts.sample_react_branches import canonical
from src.passage_policy import document
from src.retriever import HotpotRetriever
from src.tools import build_tools


class RefinementTests(unittest.TestCase):
    def test_sentence_window_matches_reader_including_partial_sentence(self):
        r={"_id":"1","question":"?", "context":[["T",[" A ","x"*1396,"bbb","never"]]]}
        visible=sentences(r,document(r),[0])
        self.assertEqual([(v[2],v[3]) for v in visible.values()],[("A",True),("x"*1396,True),("b",False)])
        self.assertEqual(facts({"supporting_facts":{"title":["T"],"sent_id":[0]}}),[("T",0)])

    def test_counterfactual_branch_does_not_mutate_shared_prompt(self):
        prompt=[dict(role="user",content="Calculate")]
        tools=build_tools(HotpotRetriever([]))
        first=execute(tools,"Action: calculator[13*9]")
        self.assertEqual(first["text"],"117")
        self.assertFalse(execute(tools,"Action: calculator[13x9]")["ok"])
        self.assertEqual(after(prompt,first)[-1]["content"],"Observation: 117")
        self.assertEqual(len(prompt),1)
        self.assertEqual(canonical("Action: calculator[13*9]\nObservation: Fake"),first["action"])
        self.assertEqual(execute(tools,"Final Answer: 117")["text"],"117")

    def test_signature_grade_distinguishes_wrong_value_and_invalid_key(self):
        task=dict(kind="repair",target={"api_name":"tool","parameters":{"text":"X"}},
                  available={"tool":{"required":["text"],"allowed":["text"]}})
        self.assertTrue(grade(task,'{"api_name":"tool","parameters":{"q":"X"}}')["bad_args"])
        other=grade(task,'{"api_name":"tool","parameters":{"text":"Y"}}')
        self.assertFalse(other["correct"] or other["bad_args"])
        self.assertTrue(grade(task,'{"api_name":"missing","parameters":{}}')["unknown"])
        self.assertTrue(grade(task,'not json')["malformed"])
        self.assertTrue(grade(dict(kind="validate",target="REJECT"),"reject")["correct"])

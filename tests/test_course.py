import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.agent import ReActAgent
from src.build_preferences import build_dpo_pairs
from src.course_study import decision_pair
from src.parser import assistant_turn
from src.utils import load_config
from scripts.audit_msagent import audit


class Replies:
    def __init__(self, replies):
        self.replies = iter(replies)

    def generate(self, messages):
        return next(self.replies)


class CourseTests(unittest.TestCase):
    def run_case(self, replies):
        cfg = load_config("configs/config.yaml")
        return ReActAgent(Replies(replies), cfg).run(
            "toy", "What is 20 + 3?", "23", [("Arithmetic", "The year is 23.")]).to_dict()

    def test_primary_failure_and_clean_success(self):
        correct = self.run_case(["Action: calculator[20+3]", "Final Answer: 23"])
        self.assertTrue(correct["success"])
        self.assertIsNone(correct["failure_type"])
        self.assertEqual(correct["conversation"][3]["content"], "Observation: 23")
        repaired = self.run_case(["Action: nonexistent[20+3]", "Final Answer: 23"])
        self.assertTrue(repaired["success"])
        self.assertEqual(repaired["failure_type"], "hallucination")
        bad = self.run_case(["Action: calculator[not_a_number]", "Final Answer: 0"])
        self.assertEqual(bad["param_error_events"], 1)
        pair, = build_dpo_pairs([correct, repaired, bad], 10)
        self.assertEqual(pair["rejected_type"], "hallucination")
        self.assertFalse(build_dpo_pairs([correct, dict(bad, question_id="other")], 10))

    def test_repeated_unknown_tool_counts_both_events(self):
        row = self.run_case(["Action: missing[x]", "Action: missing[x]",
                             "Action: calculator[1+1]", "Action: missing[x]"])
        self.assertEqual(row["hallucination_events"], 3)
        self.assertEqual(row["loop_events"], 1)
        self.assertTrue(row["loop_detected"])
        self.assertEqual(row["num_tool_calls"], 4)
        self.assertEqual(row["failure_type"], "repeated_call")
        self.assertEqual(sum("Error: unknown tool" in m["content"] for m in row["conversation"]), 2)

    def test_nonconsecutive_loop_and_decision_target(self):
        bad = self.run_case(["Action: search[year]", "Action: calculator[1+1]",
                             "Action: search[year]", "Action: calculator[3+3]", "Action: search[year]"])
        good = self.run_case(["Action: search[year]", "Final Answer: 23"])
        self.assertEqual(bad["failure_type"], "repeated_call")
        self.assertEqual(bad["num_tool_calls"], 5)
        pair, = build_dpo_pairs([good, bad], 10)
        decision = decision_pair(pair)
        self.assertEqual(decision["prompt"][-1], good["conversation"][3])
        self.assertEqual(decision["chosen"], [good["conversation"][4]])
        self.assertEqual(decision["rejected"], [bad["conversation"][4]])

    def test_only_runtime_can_supply_observations(self):
        raw = "Thought: compute\nAction: calculator[20+3]\nObservation: 99\nFinal Answer: 99"
        row = self.run_case([raw, "Final Answer: 23"])
        self.assertEqual(row["conversation"][2]["content"], "Thought: compute\nAction: calculator[20+3]")
        self.assertEqual(row["conversation"][3]["content"], "Observation: 23")
        self.assertEqual(assistant_turn("Observation: 99\nAction: search[x]"), "")

    def test_msagent_schema_and_malformed_record(self):
        spec = {"plugin_name": "sum", "plugin_schema_for_model": {
            "paths": [{"name": "sum", "parameters": [{"name":"a","required":"True"}]}]}}
        blocks = [json.dumps({"api_name":"sum","parameters":{"a":1}}),
                  json.dumps({"api_name":"sum","parameters":{}}), "invalid",
                  json.dumps({"api_name":"other","parameters":{}})]
        row = {"id":"example","conversations":[{"from":"system","value":json.dumps(spec)},
               {"from":"assistant","value":"".join("<|startofthink|>"+b+"<|endofthink|>" for b in blocks)}]}
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"sample.jsonl"
            file.write_text(json.dumps(row), encoding="utf-8")
            counts = audit(file)["counts"]
        self.assertEqual([counts[k] for k in ("matched_name_and_keys","key_mismatch","invalid_json","unmatched_declaration")], [1,1,1,1])


import unittest

from src.passage_policy import document,parse,read_prompt,select_batch,teacher_states


class PassagePolicyTests(unittest.TestCase):
    def setUp(self):
        self.row={"_id":"test","question":"Which linked place?","answer":"secret_answer",
                  "context":[["Site",["It was established by a builder."]],["Builder",["The builder lived in Rome."]],
                             ["Noise",["Other material."]]],"supporting_facts":{"title":["Site","Builder"],"sent_id":[0,0]}}

    def test_each_preference_changes_an_executable_action(self):
        example=document(self.row)
        self.assertNotIn("answer",example)
        self.assertNotIn("supporting_facts",example)
        samples=teacher_states(self.row)
        self.assertEqual([s["stage"] for s in samples],["start","bridge","finish"])
        for s in samples:
            a,b=[parse(s[k][0]["content"],3) for k in ("chosen","rejected")]
            self.assertNotEqual(a,b)
            self.assertNotIn("invalid",[a[0],b[0]])
            self.assertNotIn("secret_answer",str(s["prompt"]))

    def test_agent_records_repetition_and_reader_only_sees_opened_text(self):
        class Duplicate:
            def generate_batch(self,prompts,**kwargs):
                return ["OPEN 1"]*len(prompts)
        x=document(self.row)
        result,=select_batch(Duplicate(),[x])
        self.assertEqual(result["end"],"repeated")
        self.assertEqual(result["opened"],[0])
        prompt=read_prompt(x,result["opened"])[1]["content"]
        self.assertIn(x["docs"][0][1],prompt)
        self.assertNotIn(x["docs"][1][1],prompt)
        self.assertEqual(parse("OPEN 0",3),("invalid",None))


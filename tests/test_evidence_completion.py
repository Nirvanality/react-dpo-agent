import unittest

from src.evidence_completion import complete,verify_batch


class EvidenceCompletionTests(unittest.TestCase):
    def test_adds_only_missing_evidence_and_follows_title_mention(self):
        item={"question":"Who wrote the book?","docs":[("Book","The author was Green Fox."),
              ("Other book","A book about writing."),("Green Fox","The author's biography.")]}
        self.assertEqual(complete(item,[0]),[0,2])
        self.assertEqual(complete(item,[1,0]),[1,0])
        self.assertEqual(complete(dict(question="Q",docs=[]),[]),[])

    def test_extracts_last_answer_line_and_keeps_raw_generation(self):
        class Stub:
            def generate_batch(self,prompts,**kwargs):
                return ["Evidence: the city is named.\nAnswer: Paris"]
        result,raw=verify_batch(Stub(),[{"question":"Where?","docs":[("France","Paris")]}],[[0]])
        self.assertEqual(result,["Paris"])
        self.assertIn("Evidence:",raw[0])


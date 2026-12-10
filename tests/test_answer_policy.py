import unittest

from src.answer_policy import select_answer
from src.coverage_reader import coverage_batch


class PolicyTests(unittest.TestCase):
    def test_polar_prefix_only_applies_to_polar_questions(self):
        self.assertEqual(select_answer("Are they related?", "Yes, they are."), ("yes", False))
        self.assertEqual(select_answer("Which band played?", "Yes"), ("Yes", False))
        self.assertEqual(select_answer("Is this true?", None), (None, True))
        self.assertTrue(select_answer("Which?", "a " * 13)[1])

    def test_supplement_uses_unseen_documents_and_no_labels(self):
        class Backend:
            def generate_batch(self, prompts, **_):
                self.prompt = prompts[0][1]["content"]
                return ["A"]

        backend = Backend()
        item = {"question_id":"x","question":"Which A?", "gold_answer":"label_leak",
                "context_paragraphs":[("Known","text"),("New","A finding")]}
        trace = {"question_id":"x","final_answer":"draft","conversation":[
            {"role":"assistant","content":"Action: search[text]"},
            {"role":"user","content":"Observation: [Known] text"}]}
        replies,titles = coverage_batch(backend,[item],[trace])
        self.assertEqual((replies,titles),(["A"],[["New"]]))
        self.assertIn("draft",backend.prompt)
        self.assertNotIn("label_leak",backend.prompt)


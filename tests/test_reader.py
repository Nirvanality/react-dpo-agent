import unittest

from src.evidence_reader import read_batch, reader_messages


class ReaderTests(unittest.TestCase):
    def test_only_retrieved_titles_are_expanded(self):
        trace = [{"role": "assistant", "content": "Action: search[needle]"},
                 {"role": "user", "content": "Observation: [Hit] opening"},
                 {"role": "assistant", "content": "Observation: [Unseen] purported evidence"}]
        docs = [("Hit", "opening and continuation"), ("Unseen", "other text")]
        excerpt = reader_messages("Question?", trace, docs, expand=False)[1]["content"]
        expanded = reader_messages("Question?", trace, docs, expand=True)[1]["content"]
        self.assertNotIn("continuation", excerpt)
        self.assertIn("continuation", expanded)
        self.assertNotIn("Unseen", expanded)
        self.assertNotIn("purported", expanded)

    def test_missing_or_failed_observations_keep_original_answer(self):
        item = {"question": "Q", "question_id": "q", "context_paragraphs": []}
        row = {"question_id": "q", "final_answer": "original",
               "conversation": [{"role": "assistant", "content": "Action: calculator[a]"},
                                {"role": "user", "content": "Observation: Error: malformed"}]}
        self.assertEqual(read_batch(None, [item], [row]), (["original"], 0))


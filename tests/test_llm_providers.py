import json
import unittest
from pathlib import Path

from rag.llm.groq_provider import EXPANSION_MAX_TOKENS, GroqProvider
from rag.llm.template_provider import TemplateProvider
from tests.fakes import FakeGroqService

CONTEXT = (
    "[Source 1]\nTitle: T\nURL: u\nScore: 1\nContent: " + "alpha beta gamma delta epsilon zeta " * 2 + "\n---\n"
    "[Source 2]\nTitle: T\nURL: u\nScore: 1\nContent: short\n---\n"
    "[Source 3]\nTitle: T\nURL: u\nScore: 1\nContent: " + "one two three four five six seven" + "\n---\n"
)


class TemplateProviderTests(unittest.TestCase):
    def test_expand_is_identity(self):
        self.assertEqual(TemplateProvider().expand_query("x"), ["x"])

    def test_not_llm_backed(self):
        p = TemplateProvider()
        self.assertFalse(p.is_llm_backed)
        self.assertIsNone(p.model)

    def test_answer_bullets_skip_short_and_limit_three(self):
        out = TemplateProvider().generate_answer("q?", CONTEXT, 100)
        self.assertTrue(out.startswith("Based on the information from NIT Kurukshetra's website, here's what I found regarding 'q?':\n\n"))
        self.assertEqual(out.count("• "), 2)  # the short chunk is skipped
        self.assertTrue(out.endswith("official NIT Kurukshetra website."))

    def test_answer_limited_info(self):
        out = TemplateProvider().generate_answer("q", "[Source 1]\nContent: tiny\n", 100)
        self.assertIn("The retrieved information appears to be limited.", out)

    def test_matches_baseline_text_for_real_context(self):
        baseline = Path(__file__).parent / "golden" / "baseline.json"
        if not baseline.exists():
            self.skipTest("no baseline")
        data = json.loads(baseline.read_text(encoding="utf-8"))
        for entry in data["mode_A"]:
            got = TemplateProvider().generate_answer(entry["query"], entry["context"], 1024)
            self.assertEqual(got, entry["answer"]["response"])


class GroqProviderTests(unittest.TestCase):
    def test_expand_dedupes_puts_original_first_and_caps(self):
        svc = FakeGroqService(response="b\na\n\nc\nd\ne")
        out = GroqProvider(svc).expand_query("a", variation_count=3)
        self.assertEqual(out, ["a", "b", "c", "d"])
        call = svc.generate_calls[0]
        self.assertEqual((call["max_tokens"], call["temperature"]), (EXPANSION_MAX_TOKENS, 0.7))
        self.assertIn("User Question: a", call["prompt"])

    def test_expand_failure_returns_original(self):
        self.assertEqual(GroqProvider(FakeGroqService(fail=True)).expand_query("q"), ["q"])

    def test_answer_passes_max_tokens(self):
        svc = FakeGroqService(rag_response="hello")
        self.assertEqual(GroqProvider(svc).generate_answer("q", "ctx", 321), "hello")
        self.assertEqual(svc.rag_calls, [("q", "ctx", 321)])

    def test_answer_failure_falls_back_to_template(self):
        out = GroqProvider(FakeGroqService(fail=True)).generate_answer("q", CONTEXT, 10)
        self.assertIn("here's what I found regarding 'q'", out)

    def test_properties(self):
        p = GroqProvider(FakeGroqService())
        self.assertTrue(p.is_llm_backed)
        self.assertEqual(p.model, "fake-groq-model")
        self.assertEqual(p.info()["name"], "groq")


if __name__ == "__main__":
    unittest.main()

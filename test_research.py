
import unittest

from tools.research import search_research

class ResearchTests(unittest.TestCase):
    def test_searches_local_research_dataset(self) -> None:
        result = search_research("Generative AI education benefits risks")
        self.assertEqual(result["total_results"], 5)
        self.assertEqual(len(result["results"]), 5)
        self.assertIn("not live internet research", result["source"])

    def test_rejects_empty_and_non_text_queries(self) -> None:
        for query in (" ", None):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    search_research(query)

    def test_rejects_oversized_query(self) -> None:
        with self.assertRaisesRegex(ValueError, "500 characters"):
            search_research("x" * 501)


if __name__ == "__main__":
    unittest.main()

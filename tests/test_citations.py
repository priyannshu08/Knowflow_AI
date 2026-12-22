import unittest

from src.generator import REFUSAL, validate_response

CHUNK = {"page_title": "Testing", "section": "Client", "section_url": "https://fastapi.tiangolo.com/tutorial/testing/#client", "content": "Use the client.\n```python\nprint('test')\n```"}
ANSWER = "**Answer**\n\nUse the client.\n\n**Code Example**\n\n```python\nprint('test')\n```\n\n**Source**\n\nTesting - Client\nhttps://fastapi.tiangolo.com/tutorial/testing/#client"


class CitationTests(unittest.TestCase):
    def test_supported(self) -> None:
        self.assertTrue(validate_response(ANSWER, [CHUNK])[0])

    def test_fabricated_link_rejected(self) -> None:
        self.assertFalse(validate_response(ANSWER.replace("#client", "#invented"), [CHUNK])[0])

    def test_unsupported_claim_rejected(self) -> None:
        self.assertFalse(validate_response(ANSWER.replace("Use the client.", "The client is infallible."), [CHUNK])[0])

    def test_refusal(self) -> None:
        self.assertTrue(validate_response(REFUSAL, [CHUNK])[0])

    def test_refusal_accepts_line_spacing_variations(self) -> None:
        variants = [REFUSAL.replace("\n\n", "  \n"), REFUSAL.replace("\n", "\r\n"),
                    "\n  " + REFUSAL.replace("\n", "\n  ") + "  \n",
                    REFUSAL.replace("\n\n", "\n\n\n")]
        for text in variants:
            with self.subTest(text=text):
                self.assertTrue(validate_response(text, [CHUNK])[0])

    def test_refusal_rejects_extra_or_changed_content(self) -> None:
        variants = [REFUSAL + "\nEnable the invented option.",
                    REFUSAL.replace("Not applicable.", "Use automatic_lunar_failover=True."),
                    REFUSAL.replace("Not found in the docs", "Not found in the documentation"),
                    REFUSAL.replace("**Source**", "**References**"),
                    REFUSAL.replace("No supporting documentation found.", ""),
                    "Not found in the docs"]
        for text in variants:
            with self.subTest(text=text):
                self.assertFalse(validate_response(text, [CHUNK])[0])

    def test_multiple_chunks_for_same_section(self) -> None:
        later = {**CHUNK, "content": "An unrelated continuation."}
        self.assertTrue(validate_response(ANSWER, [CHUNK, later])[0])
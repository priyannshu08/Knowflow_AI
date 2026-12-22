import unittest

from src.chunking import chunk_document, chunk_evidence_document, sections


class ChunkingTests(unittest.TestCase):
    def test_explicit_and_duplicate_anchors(self) -> None:
        result = sections("# A\n## My section { #exact }\nText\n## Repeated\nOne\n## Repeated\nTwo")
        self.assertEqual([item["anchor"] for item in result], ["a", "exact", "repeated", "repeated_1"])
        self.assertEqual(result[1]["heading_path"], ["A", "My section"])

    def test_code_heading_is_not_section(self) -> None:
        self.assertEqual(len(sections("# Page\n```python\n# comment\nprint(1)\n```")), 1)

    def test_stable_bounded_chunks(self) -> None:
        document = {"page_title": "A", "source_file": "a.md", "source_url": "https://fastapi.tiangolo.com/a/", "content": "# A\n" + "Words. " * 500}
        chunks = chunk_document(document, 256, 20)
        self.assertTrue(all(len(item["content"]) <= 256 for item in chunks))
        self.assertEqual(chunks, chunk_document(document, 256, 20))


    def test_evidence_keeps_oversized_example_and_intro_together(self) -> None:
        code = "```python\n" + "print('complete example')\n" * 20 + "```"
        intro = "This example returns a greeting."
        document = {"page_title": "A", "source_file": "a.md", "source_url": "https://example.com/a/",
                    "content": "# A\n\n" + intro + "\n\n" + code + "\n\nAfter the example."}
        chunks = chunk_evidence_document(document, 128)
        examples = [chunk for chunk in chunks if "```" in chunk["content"]]
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["content"], intro + "\n\n" + code)
        self.assertGreater(len(examples[0]["content"].encode("utf-8")), 128)
        self.assertTrue(any("After the example." in chunk["content"] for chunk in chunks))
        self.assertEqual(chunks, chunk_evidence_document(document, 128))
        self.assertTrue(all(chunk["section_url"] == "https://example.com/a/#a" for chunk in chunks))

    def test_evidence_uses_bytes_and_preserves_paragraphs(self) -> None:
        paragraph = "\u00e9" * 40
        document = {"source_file": "a.md", "source_url": "https://example.com/a/",
                    "content": "# A\n\n" + paragraph + "\n\n" + paragraph}
        chunks = chunk_evidence_document(document, 128)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk["content"].encode("utf-8")) <= 128 for chunk in chunks))
        self.assertEqual(sum(chunk["content"].count(paragraph) for chunk in chunks), 2)
        with self.assertRaises(ValueError):
            chunk_evidence_document(document, 127)

    def test_evidence_preserves_long_fences_and_tildes(self) -> None:
        code = "````python\nvalue = '```'\nprint(value)\n````"
        other = "~~~python\nprint('second')\n~~~"
        document = {"source_file": "a.md", "source_url": "https://example.com/a/",
                    "content": "# A\n\nIntro.\n\n" + code + "\n\nSecond example.\n\n" + other}
        chunks = chunk_evidence_document(document, 128)
        self.assertTrue(any("Intro.\n\n" + code in chunk["content"] for chunk in chunks))
        self.assertTrue(any("Second example.\n\n" + other in chunk["content"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
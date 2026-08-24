import os
import sys
import unittest
from unittest import mock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from dsrag.dsparse.sectioning_and_chunking.semantic_sectioning import (
    _is_tool_choice_rejection,
    _parse_structured_document,
    get_structured_document_for_window,
    StructuredDocument,
)


class TestToolChoiceRejection(unittest.TestCase):
    def test__detects_modelverse_thinking_mode_rejection(self):
        error = RuntimeError(
            "Error code: 400 - tool_choice parameter does not support "
            "being set to required or object in thinking mode"
        )
        self.assertTrue(_is_tool_choice_rejection(error))

    def test__does_not_match_unrelated_errors(self):
        for error in (
            RuntimeError("Error code: 429 - rate limit exceeded"),
            RuntimeError("Error code: 400 - context length exceeded"),
            RuntimeError("tool_choice is not allowed for this model"),
            ValueError("boom"),
        ):
            self.assertFalse(_is_tool_choice_rejection(error), msg=error)


class TestParseStructuredDocument(unittest.TestCase):
    def test__parses_bare_json(self):
        raw = '{"sections": [{"title": "Intro", "start_index": 0}, {"title": "Body", "start_index": 5}]}'
        doc = _parse_structured_document(raw)
        self.assertEqual(len(doc.sections), 2)
        self.assertEqual(doc.sections[1].title, "Body")
        self.assertEqual(doc.sections[1].start_index, 5)

    def test__parses_markdown_fenced_json(self):
        raw = '```json\n{"sections": [{"title": "Intro", "start_index": 0}]}\n```'
        doc = _parse_structured_document(raw)
        self.assertEqual(len(doc.sections), 1)

    def test__tolerates_prose_around_json(self):
        raw = (
            'Here is the result:\n{"sections": [{"title": "Intro", '
            '"start_index": 0}]}\nHope that helps.'
        )
        doc = _parse_structured_document(raw)
        self.assertEqual(len(doc.sections), 1)

    def test__handles_nested_braces_inside_strings(self):
        raw = (
            '{"sections": [{"title": "Braces {in} title", '
            '"start_index": 0}]}'
        )
        doc = _parse_structured_document(raw)
        self.assertEqual(doc.sections[0].title, "Braces {in} title")

    def test__raises_on_missing_json_object(self):
        with self.assertRaises(ValueError):
            _parse_structured_document("no json here at all")

    def test__raises_on_unbalanced_json(self):
        with self.assertRaises(ValueError):
            _parse_structured_document('{"sections": [{"title": "Intro", "start_index": 0}]')

    def test__raises_on_invalid_schema(self):
        # start_index is required by DocumentSection
        with self.assertRaises(Exception):
            _parse_structured_document('{"sections": [{"title": "Intro"}]}')


class TestToolChoiceFallback(unittest.TestCase):
    """End-to-end fallback: instructor call rejects with the ModelVerse
    thinking-mode 400, the openai branch retries once as a plain chat call
    and parses the JSON response."""

    def test__falls_back_to_plain_chat_on_thinking_mode_rejection(self):
        rejection = RuntimeError(
            "Error code: 400 - tool_choice parameter does not support "
            "being set to required or object in thinking mode"
        )

        class _BadCompletions:
            def create(self, **kwargs):
                raise rejection

        class _BadChat:
            completions = _BadCompletions()

        class _BadClient:
            chat = _BadChat()

        def _fake_from_openai(client):
            return _BadClient()

        class _GoodCompletions:
            def create(self, **kwargs):
                payload = (
                    '{"sections": [{"title": "Intro", "start_index": 0}, '
                    '{"title": "Body", "start_index": 5}]}'
                )
                return type(
                    "Resp",
                    (),
                    {
                        "choices": [
                            type(
                                "C",
                                (),
                                {
                                    "message": type(
                                        "M", (), {"content": payload}
                                    )()
                                },
                            )()
                        ]
                    },
                )()

        class _GoodChat:
            completions = _GoodCompletions()

        class _GoodClient:
            chat = _GoodChat()

        import instructor
        import openai

        with mock.patch.dict(
            os.environ,
            {"DSRAG_OPENAI_BASE_URL": "http://modelverse.local", "OPENAI_API_KEY": "k"},
        ):
            with mock.patch.object(
                instructor, "from_openai", side_effect=_fake_from_openai
            ), mock.patch("openai.OpenAI", return_value=_GoodClient()):
                doc = get_structured_document_for_window(
                    "[0] hello\n[1] world", 0, "openai", "deepseek-v4-flash", "en"
                )
        self.assertEqual(len(doc.sections), 2)
        self.assertEqual(doc.sections[1].title, "Body")
        self.assertEqual(doc.sections[1].start_index, 5)

    def test__does_not_fall_back_on_unrelated_errors(self):
        class _BadCompletions:
            def create(self, **kwargs):
                raise RuntimeError("Error code: 429 - rate limit exceeded")

        class _BadChat:
            completions = _BadCompletions()

        class _BadClient:
            chat = _BadChat()

        import instructor
        import openai

        with mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "k"}, clear=False
        ):
            with mock.patch.object(
                instructor, "from_openai", return_value=_BadClient()
            ), mock.patch("openai.OpenAI", return_value=_BadClient()):
                with self.assertRaises(RuntimeError):
                    get_structured_document_for_window(
                        "[0] hello", 0, "openai", "deepseek-v4-flash", "en"
                    )


if __name__ == "__main__":
    unittest.main()

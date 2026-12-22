import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from src.api_client import FreeAPIClient, request_token_bound
from src.utils import write_json


class APITests(unittest.TestCase):
    schema = {"type": "object", "properties": {"answer": {"type": "string"}},
              "required": ["answer"], "additionalProperties": False}

    def test_api_errors_are_retained_redacted_and_single_attempt_mode_never_retries(self) -> None:
        for status in (400, 429, 503):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
                client = self.client_in(temporary, API_MAX_ATTEMPTS="1")
                response = httpx.Response(status, json={"error": {"code": "fixture_error", "message": "test-placeholder was rejected"}})
                with patch("src.api_client.httpx.post", return_value=response) as post:
                    with self.assertRaises(RuntimeError):
                        client.generate([{"role": "user", "content": "Private question sentinel"}])
                    post.assert_called_once()
                errors = list((client.cache / "errors").glob("*.json"))
                self.assertEqual(len(errors), 1)
                contents = errors[0].read_text(encoding="utf-8")
                self.assertNotIn("test-placeholder", contents)
                self.assertNotIn("Private question sentinel", contents)
                saved = json.loads(contents)
                self.assertEqual(saved["http_status"], status)
                self.assertIn("fixture_error", saved["error_details"])
                self.assertIn("[REDACTED]", saved["error_details"])
                self.assertFalse((client.cache / "request_budget.lock").exists())
                self.assertEqual(json.loads(client.budget_path.read_text())["attempts"], 1)

    def test_structured_payload_and_cache_are_separate_from_plain_text(self) -> None:
        body = {"choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"ok"}'}}], "usage": {"total_tokens": 30}}
        messages = [{"role": "user", "content": "Return JSON"}]
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary, API_MODEL="openai/gpt-oss-120b")
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json=body)) as post:
                client.generate(messages)
                self.assertNotIn("response_format", post.call_args.kwargs["json"])
                client.generate(messages, response_schema=self.schema)
                format_payload = post.call_args.kwargs["json"]["response_format"]
                self.assertEqual(format_payload["type"], "json_schema")
                self.assertIs(format_payload["json_schema"]["strict"], True)
                self.assertEqual(format_payload["json_schema"]["schema"], self.schema)
                before = client.budget_path.read_bytes()
                client.generate(messages, response_schema=self.schema)
                self.assertEqual(post.call_count, 2)
                self.assertEqual(client.budget_path.read_bytes(), before)
                client.generate(messages, response_schema={**self.schema, "description": "Changed schema"})
                self.assertEqual(post.call_count, 3)

    def test_structured_schema_counts_toward_preflight_bound(self) -> None:
        messages = [{"role": "user", "content": "Return JSON"}]
        plain = request_token_bound(messages, 256)
        structured = request_token_bound(messages, 256, self.schema)
        self.assertGreater(structured, plain)
        with tempfile.TemporaryDirectory() as temporary:
            client = self.client_in(temporary, API_MODEL="openai/gpt-oss-120b", API_MAX_TOKENS_PER_REQUEST=str(structured - 1))
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "token allowance"):
                    client.generate(messages, response_schema=self.schema)
                post.assert_not_called()
            self.assertFalse(client.budget_path.exists())

    def test_incomplete_structured_response_is_cached_and_stops_without_retry(self) -> None:
        for finish, text, refusal in (("length", '{"answer":"ok"}', None), ("stop", "", None),
                                       ("stop", '{\\"answer\\":true}', None), ("stop", '[]', None),
                                       ("stop", '{"answer":"ok"}', "refused")):
            with self.subTest(finish=finish, text=text), tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
                client = self.client_in(temporary, API_MODEL="openai/gpt-oss-120b")
                body = {"choices": [{"finish_reason": finish, "message": {"content": text, "refusal": refusal}}], "usage": {"total_tokens": 30}}
                with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json=body)) as post:
                    for _ in range(2):
                        with self.assertRaisesRegex(RuntimeError, "Structured response"):
                            client.generate([{"role": "user", "content": "JSON"}], response_schema=self.schema)
                    post.assert_called_once()
                self.assertEqual(json.loads(client.budget_path.read_text())["attempts"], 1)

    def test_unsupported_structured_provider_or_model_fails_before_network(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            for limits in ({}, {"API_PROVIDER": "gemini", "GEMINI_API_KEY": "test-placeholder"}):
                client = self.client_in(temporary, **limits)
                with patch("src.api_client.httpx.post") as post:
                    with self.assertRaisesRegex(ValueError, "configured only"):
                        client.generate([{"role": "user", "content": "JSON"}], response_schema=self.schema)
                    post.assert_not_called()

    def setUp(self) -> None:
        network = patch("src.api_client.httpx.post", side_effect=AssertionError("Unexpected network call in offline test"))
        network.start()
        self.addCleanup(network.stop)

    def client_in(self, folder: str, **limits: str) -> FreeAPIClient:
        environment = {"API_PROVIDER": "groq", "GROQ_API_KEY": "test-placeholder", "API_MODEL": "test-model",
                       "FREE_TIER_CONFIRMED": "true", "API_MAX_REQUESTS": "20", "API_REQUESTS_PER_MINUTE": "1",
                       "API_MAX_TOKENS_PER_REQUEST": "7600", "API_MAX_TOKENS_PER_DAY": "150000", **limits}
        with patch.dict(os.environ, environment, clear=True):
            client = FreeAPIClient()
        client.cache = Path(folder)
        client.budget_path = client.cache / "budget.json"
        return client

    def test_daily_reservations_persist_across_clients_and_count_retries(self) -> None:
        messages = [{"role": "user", "content": "test"}]
        bound = request_token_bound(messages, 256)
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary, API_MAX_TOKENS_PER_DAY=str(bound * 2))
            with patch("src.api_client.httpx.post", return_value=httpx.Response(429)) as post:
                with self.assertRaisesRegex(RuntimeError, "24-hour"):
                    client.generate(messages)
                self.assertEqual(post.call_count, 2)
            restarted = self.client_in(temporary, API_MAX_TOKENS_PER_DAY=str(bound * 2))
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "24-hour"):
                    restarted.generate(messages)
                post.assert_not_called()
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["attempts"], 2)
            self.assertEqual(sum(record["tokens"] for record in budget["token_reservations"]), bound * 2)
            self.assertFalse((client.cache / "request_budget.lock").exists())

    def test_success_reconciles_usage_and_cache_does_not_consume_budget(self) -> None:
        body = {"choices": [{"message": {"content": "cached"}}], "usage": {"total_tokens": 30}}
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary, API_MAX_REQUESTS="1")
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json=body)) as post:
                self.assertEqual(client.generate([{"role": "user", "content": "test"}]), "cached")
                before = client.budget_path.read_bytes()
                self.assertEqual(client.generate([{"role": "user", "content": "test"}]), "cached")
                self.assertEqual(post.call_count, 1)
                self.assertEqual(client.budget_path.read_bytes(), before)
            budget = json.loads(before)
            self.assertEqual(budget["attempts"], 1)
            self.assertEqual(budget["token_reservations"][-1]["tokens"], 30)

    def test_legacy_usage_is_carried_forward_without_resetting_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary)
            write_json(client.budget_path, {"attempts": 1})
            write_json(client.cache / "old-response.json", {"usage": {"total_tokens": 100}})
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})):
                client.generate([{"role": "user", "content": "next"}])
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["attempts"], 2)
            self.assertEqual(budget["token_reservations"][0]["tokens"], 100)
            self.assertEqual(len(budget["token_reservations"]), 2)

    def test_incomplete_legacy_usage_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = self.client_in(temporary)
            write_json(client.budget_path, {"attempts": 18})
            before = client.budget_path.read_bytes()
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "Legacy token usage"):
                    client.generate([{"role": "user", "content": "next"}])
                post.assert_not_called()
            self.assertEqual(client.budget_path.read_bytes(), before)

    def test_expired_tokens_do_not_reset_lifetime_request_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.time", return_value=200000):
            client = self.client_in(temporary, API_MAX_REQUESTS="20")
            write_json(client.budget_path, {"attempts": 20, "token_budget_version": 1,
                                          "token_reservations": [{"at": 100000, "tokens": 150000}], "last_attempt_at": 100000})
            self.assertEqual(client._load_budget(200000)["token_reservations"], [])
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "request budget exhausted"):
                    client.generate([{"role": "user", "content": "next"}])
                post.assert_not_called()

    def test_lock_blocks_concurrent_caller(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = self.client_in(temporary)
            lock = client.cache / "request_budget.lock"
            lock.touch()
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    client.generate([{"role": "user", "content": "next"}])
                post.assert_not_called()
            self.assertTrue(lock.exists())

    def test_restart_observes_persisted_spacing_and_backward_clock_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = self.client_in(temporary)
            write_json(client.budget_path, {"attempts": 1, "token_budget_version": 1,
                                          "token_reservations": [{"at": 100000, "tokens": 10}], "last_attempt_at": 100000})
            with self.assertRaisesRegex(RuntimeError, "Clock moved backwards"):
                client._load_budget(99999)
            with patch("src.api_client.time.time", side_effect=[100010, 100060]), patch("src.api_client.time.sleep") as sleep:
                client._reserve_request(100)
                sleep.assert_called_once_with(50)

    def test_usage_overrun_blocks_future_requests(self) -> None:
        body = {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 9000}}
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary)
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json=body)) as post:
                with self.assertRaisesRegex(RuntimeError, "exceeded"):
                    client.generate([{"role": "user", "content": "first"}])
                with self.assertRaisesRegex(RuntimeError, "requires review"):
                    client.generate([{"role": "user", "content": "next"}])
                self.assertEqual(post.call_count, 1)

    def test_expired_reservations_allow_new_request(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.time", return_value=200000), patch("src.api_client.time.sleep"):
            client = self.client_in(temporary)
            write_json(client.budget_path, {"attempts": 1, "token_budget_version": 1,
                                          "token_reservations": [{"at": 100000, "tokens": 150000}], "last_attempt_at": 100000})
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})) as post:
                self.assertEqual(client.generate([{"role": "user", "content": "next"}]), "ok")
                post.assert_called_once()
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["attempts"], 2)
            self.assertEqual(len(budget["token_reservations"]), 1)

    def test_transport_failure_keeps_reservation_and_request_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary, API_MAX_REQUESTS="1")
            messages = [{"role": "user", "content": "test"}]
            with patch("src.api_client.httpx.post", side_effect=httpx.ConnectError("offline")) as post:
                with self.assertRaisesRegex(RuntimeError, "request budget exhausted"):
                    client.generate(messages)
                post.assert_called_once()
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["attempts"], 1)
            self.assertEqual(budget["token_reservations"][-1]["tokens"], request_token_bound(messages, 256))

    def test_missing_usage_keeps_conservative_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary)
            messages = [{"role": "user", "content": "test"}]
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})):
                client.generate(messages)
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["token_reservations"][-1]["tokens"], request_token_bound(messages, 256))

    def test_invalid_budget_and_configuration_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            for limits in ({"API_MAX_TOKENS_PER_DAY": "0"}, {"API_MAX_TOKENS_PER_DAY": "200001"},
                           {"API_MAX_TOKENS_PER_REQUEST": "8001"}, {"API_REQUESTS_PER_MINUTE": "0"}):
                with self.subTest(limits=limits), self.assertRaises(ValueError):
                    self.client_in(temporary, **limits)
            client = self.client_in(temporary)
            write_json(client.budget_path, {"attempts": -1})
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "Invalid API budget"):
                    client.generate([{"role": "user", "content": "test"}])
                post.assert_not_called()

    def test_gemini_usage_is_reconciled_without_live_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch("src.api_client.time.sleep"):
            client = self.client_in(temporary, API_PROVIDER="gemini", GEMINI_API_KEY="test-placeholder")
            body = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}], "usageMetadata": {"totalTokenCount": 30}}
            with patch("src.api_client.httpx.post", return_value=httpx.Response(200, json=body)):
                self.assertEqual(client.generate([{"role": "user", "content": "test"}]), "ok")
            budget = json.loads(client.budget_path.read_text())
            self.assertEqual(budget["token_reservations"][-1]["tokens"], 30)

    def test_oversized_request_never_reaches_network(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"API_PROVIDER": "groq", "GROQ_API_KEY": "test-placeholder", "API_MODEL": "test-model", "FREE_TIER_CONFIRMED": "true"}):
            client = FreeAPIClient()
            client.cache = Path(temporary)
            client.budget_path = client.cache / "budget.json"
            with patch("src.api_client.httpx.post") as post:
                with self.assertRaisesRegex(RuntimeError, "token allowance"):
                    client.generate([{"role": "user", "content": "long" * 2000}])
                post.assert_not_called()
            self.assertFalse(client.budget_path.exists())

    def test_bound_counts_utf8_and_rejects_unaccounted_payload(self) -> None:
        self.assertEqual(request_token_bound([{"role": "user", "content": "\u20ac"}], 10), 333)
        with self.assertRaises(ValueError):
            request_token_bound([{"role": "user", "content": "text", "images": "unaccounted"}], 10)
        with self.assertRaises(ValueError):
            request_token_bound([{"role": "user", "content": "text"}], 0)

    def test_free_tier_confirmation_required(self) -> None:
        with patch.dict(os.environ, {"API_PROVIDER": "groq", "GROQ_API_KEY": "test-placeholder", "API_MODEL": "test-model", "FREE_TIER_CONFIRMED": "false"}):
            with self.assertRaises(ValueError):
                FreeAPIClient()

    def test_cache_survives_parsing_and_avoids_second_request(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"API_PROVIDER": "groq", "GROQ_API_KEY": "test-placeholder", "API_MODEL": "test-model", "FREE_TIER_CONFIRMED": "true"}):
            client = FreeAPIClient()
            client.cache = Path(temporary)
            client.budget_path = client.cache / "budget.json"
            response = httpx.Response(200, json={"choices": [{"message": {"content": "cached"}}]})
            with patch("src.api_client.httpx.post", return_value=response) as post, patch("src.api_client.time.sleep"):
                self.assertEqual(client.generate([{"role": "user", "content": "test"}]), "cached")
                self.assertEqual(client.generate([{"role": "user", "content": "test"}]), "cached")
                self.assertEqual(post.call_count, 1)

    def test_rate_limit_has_bounded_retries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {"API_PROVIDER": "groq", "GROQ_API_KEY": "test-placeholder", "API_MODEL": "test-model", "FREE_TIER_CONFIRMED": "true"}):
            client = FreeAPIClient()
            client.cache = Path(temporary)
            client.budget_path = client.cache / "budget.json"
            with patch("src.api_client.httpx.post", return_value=httpx.Response(429)) as post, patch("src.api_client.time.sleep"):
                with self.assertRaises(RuntimeError):
                    client.generate([{"role": "user", "content": "test"}])
                self.assertEqual(post.call_count, 5)
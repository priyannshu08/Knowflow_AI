"""Opt-in free-tier API calls with bounded retries, request budgets and caching."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx

from src.config import ROOT
from src.utils import digest, write_json


def structured_response_format(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Structured responses require an object JSON schema")
    return {"type": "json_schema", "json_schema": {"name": "response", "strict": True, "schema": schema}}


def request_token_bound(messages: list[dict[str, str]], max_tokens: int,
                        response_schema: dict[str, Any] | None = None) -> int:
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if not messages or any(set(message) != {"role", "content"}
                           or message["role"] not in {"system", "user", "assistant"}
                           or not isinstance(message["content"], str) for message in messages):
        raise ValueError("Token safeguards require nonempty text-only chat messages")
    schema_bytes = (len(json.dumps(structured_response_format(response_schema), ensure_ascii=True,
                                  allow_nan=False).encode("utf-8")) if response_schema is not None else 0)
    return 256 + sum(len(message["content"].encode("utf-8")) + 64 for message in messages) + max_tokens + schema_bytes


class FreeAPIClient:
    def __init__(self) -> None:
        self.provider = os.getenv("API_PROVIDER", "gemini")
        if self.provider not in {"gemini", "groq"}:
            raise ValueError("API_PROVIDER must be gemini or groq")
        self.key = os.getenv("GEMINI_API_KEY" if self.provider == "gemini" else "GROQ_API_KEY", "")
        self.model = os.getenv("API_MODEL", "")
        if not self.key or not self.model:
            raise ValueError("Set the provider key and API_MODEL after checking current free-tier availability")
        if os.getenv("FREE_TIER_CONFIRMED", "false").lower() != "true":
            raise ValueError("Verify that billing is disabled and this model is free; then set FREE_TIER_CONFIRMED=true")
        self.active_model = f"Free-tier {self.provider}: {self.model} (user-confirmed tier)"
        self.cache = ROOT / "data/cache/api" / self.provider
        self.budget_path = self.cache / "request_budget.json"
        self.maximum_requests = int(os.getenv("API_MAX_REQUESTS", "250"))
        self.maximum_attempts = int(os.getenv("API_MAX_ATTEMPTS", "5"))
        if not 1 <= self.maximum_attempts <= 5:
            raise ValueError("API_MAX_ATTEMPTS must be between one and five")
        self.maximum_request_tokens = int(os.getenv("API_MAX_TOKENS_PER_REQUEST", "7600"))
        self.maximum_daily_tokens = int(os.getenv("API_MAX_TOKENS_PER_DAY", "150000"))
        if self.maximum_requests <= 0 or not 1 <= self.maximum_request_tokens <= 7600:
            raise ValueError("Request limits must be positive; token allowance cannot exceed 7600")
        if not 1 <= self.maximum_daily_tokens <= 150000:
            raise ValueError("Rolling daily token allowance must be between 1 and 150000")
        requests_per_minute = int(os.getenv("API_REQUESTS_PER_MINUTE", "5"))
        if requests_per_minute <= 0:
            raise ValueError("API_REQUESTS_PER_MINUTE must be positive")
        self.interval = max(60.0, 60 / requests_per_minute)
        self.last_request = 0.0

    def _reported_tokens(self, body: dict[str, Any]) -> int | None:
        usage = body.get("usage" if self.provider == "groq" else "usageMetadata")
        if not isinstance(usage, dict):
            return None
        total = usage.get("total_tokens" if self.provider == "groq" else "totalTokenCount")
        return total if type(total) is int and total > 0 else None

    def _load_budget(self, now: float) -> dict[str, Any]:
        budget = json.loads(self.budget_path.read_text(encoding="utf-8")) if self.budget_path.exists() else {"attempts": 0}
        if not isinstance(budget, dict) or type(budget.get("attempts")) is not int or budget["attempts"] < 0:
            raise RuntimeError("Invalid API budget; refusing to reset usage")
        if "token_budget_version" not in budget:
            records = []
            last_attempt = 0.0
            if budget["attempts"]:
                cached_paths = [path for path in self.cache.glob("*.json") if path != self.budget_path]
                last_attempt = max([self.budget_path.stat().st_mtime] + [path.stat().st_mtime for path in cached_paths])
                if now - last_attempt < 86400:
                    totals = [self._reported_tokens(json.loads(path.read_text(encoding="utf-8"))) for path in cached_paths]
                    if len(totals) != budget["attempts"] or any(total is None for total in totals):
                        raise RuntimeError("Legacy token usage is incomplete; review usage or wait 24 hours after the last activity")
                    records = [{"at": last_attempt, "tokens": sum(total for total in totals if total is not None)}]
            budget.update({"token_budget_version": 1, "token_reservations": records, "last_attempt_at": last_attempt})
        if budget["token_budget_version"] != 1 or budget.get("token_guard_violation"):
            raise RuntimeError("API token budget requires review before further requests")
        last_attempt = budget.get("last_attempt_at")
        records = budget.get("token_reservations")
        if (type(last_attempt) not in (int, float) or not math.isfinite(last_attempt)
                or last_attempt < 0 or not isinstance(records, list)):
            raise RuntimeError("Invalid token history; refusing to reset usage")
        for record in records:
            if (not isinstance(record, dict) or type(record.get("at")) not in (int, float)
                    or not math.isfinite(record["at"]) or record["at"] < 0
                    or type(record.get("tokens")) is not int or record["tokens"] <= 0):
                raise RuntimeError("Invalid token reservation; refusing to reset usage")
        if last_attempt > now or any(record["at"] > now for record in records):
            raise RuntimeError("Clock moved backwards; token budget requires review")
        budget["token_reservations"] = [record for record in records if now - record["at"] < 86400]
        return budget

    def _reserve_request(self, bound: int) -> dict[str, Any]:
        now = time.time()
        budget = self._load_budget(now)
        if budget["attempts"] >= self.maximum_requests:
            raise RuntimeError("Persistent API request budget exhausted; review account quotas before increasing API_MAX_REQUESTS")
        if sum(record["tokens"] for record in budget["token_reservations"]) + bound > self.maximum_daily_tokens:
            raise RuntimeError("Rolling 24-hour token budget exhausted; wait for older reservations to expire")
        time.sleep(max(0, self.interval - (time.monotonic() - self.last_request),
                       self.interval - (now - budget["last_attempt_at"])))
        now = time.time()
        budget = self._load_budget(now)
        budget["attempts"] += 1
        budget["token_reservations"].append({"at": now, "tokens": bound})
        budget["last_attempt_at"] = now
        write_json(self.budget_path, budget)
        self.last_request = time.monotonic()
        return budget

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 256,
                 *, response_schema: dict[str, Any] | None = None) -> str:
        if response_schema is not None and (self.provider != "groq" or self.model != "openai/gpt-oss-120b"):
            raise ValueError("Strict structured output is configured only for Groq openai/gpt-oss-120b")
        response_format = structured_response_format(response_schema) if response_schema is not None else None
        cache_key = digest([self.provider, self.model, messages, max_tokens, "v1-temperature0"] if response_format is None else
                           [self.provider, self.model, messages, max_tokens, "v2-json-schema-temperature0", response_format])
        path = self.cache / f"{cache_key}.json"
        if path.exists():
            return self._parse_generated(json.loads(path.read_text(encoding="utf-8")), response_format is not None)
        bound = request_token_bound(messages, max_tokens, response_schema)
        if bound > self.maximum_request_tokens:
            raise RuntimeError("Request exceeds conservative token allowance; reduce prompt or output size")
        self.cache.mkdir(parents=True, exist_ok=True)
        lock_path = self.cache / "request_budget.lock"
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise RuntimeError("API budget is locked; another caller may be active. Review stale locks manually after a crash") from None
        os.close(descriptor)
        try:
            return self._generate_locked(messages, max_tokens, path, bound, response_format)
        finally:
            lock_path.unlink()

    def _generate_locked(self, messages: list[dict[str, str]], max_tokens: int, path: Path, bound: int,
                         response_format: dict[str, Any] | None = None) -> str:
        if path.exists():
            return self._parse_generated(json.loads(path.read_text(encoding="utf-8")), response_format is not None)
        for attempt in range(self.maximum_attempts):
            budget = self._reserve_request(bound)
            if self.provider == "groq":
                url = "https://api.groq.com/openai/v1/chat/completions"
                headers = {"Authorization": f"Bearer {self.key}"}
                payload: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
                if response_format is not None:
                    payload["response_format"] = response_format
            else:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
                headers = {"x-goog-api-key": self.key}
                payload = {"systemInstruction": {"parts": [{"text": "\n".join(message["content"] for message in messages if message["role"] == "system")}]},
                           "contents": [{"role": "model" if message["role"] == "assistant" else "user", "parts": [{"text": message["content"]}]} for message in messages if message["role"] != "system"],
                           "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens}}
            try:
                response = httpx.post(url, headers=headers, json=payload, timeout=90)
            except httpx.TransportError:
                if attempt == self.maximum_attempts - 1:
                    raise RuntimeError("API transport failed after bounded retries") from None
                time.sleep(min(60, 2 ** (attempt + 1)))
                continue
            if response.status_code != 200:
                try:
                    body = response.json()
                    details = body.get("error", body) if isinstance(body, dict) else body
                    serialized = json.dumps(details, ensure_ascii=False)
                except ValueError:
                    serialized = response.text
                if self.key:
                    serialized = serialized.replace(self.key, "[REDACTED]")
                write_json(self.cache / "errors" / f"{budget['attempts']:06d}-{path.stem}.json",
                           {"provider": self.provider, "model": self.model, "http_status": response.status_code,
                            "attempt": budget["attempts"], "request_cache_key": path.stem,
                            "error_details": serialized[:16384], "details_truncated": len(serialized) > 16384,
                            "request_headers_saved": False, "request_messages_saved": False})
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.maximum_attempts - 1:
                    raise RuntimeError(f"API unavailable after retries: HTTP {response.status_code}")
                retry_after = response.headers.get("Retry-After", "")
                time.sleep(min(120, float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)))
                continue
            if response.status_code != 200:
                raise RuntimeError(f"API request rejected: HTTP {response.status_code}; inspect the redacted local errors directory")
            body = response.json()
            write_json(path, body)
            actual = self._reported_tokens(body)
            if actual is not None:
                budget["token_reservations"][-1]["tokens"] = actual
                if actual > bound:
                    budget["token_guard_violation"] = True
                write_json(self.budget_path, budget)
                if actual > bound:
                    raise RuntimeError("Provider usage exceeded the conservative bound; further requests require review")
            return self._parse_generated(body, response_format is not None)
        raise RuntimeError("API retries exhausted")

    def _parse_generated(self, body: dict[str, Any], structured: bool) -> str:
        if not structured:
            return self.parse(body)
        try:
            choice = body["choices"][0]
            text = self.parse(body)
            if (choice.get("finish_reason") != "stop" or choice["message"].get("refusal")
                    or not isinstance(text, str) or not text.strip() or not isinstance(json.loads(text), dict)):
                raise ValueError("Invalid structured response")
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Structured response is incomplete, refused or invalid JSON; inspect cache before retrying") from error
        return text

    def parse(self, body: dict[str, Any]) -> str:
        try:
            if self.provider == "groq":
                return body["choices"][0]["message"]["content"]
            return "".join(part.get("text", "") for part in body["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Malformed or blocked API response; cached for inspection") from error

    def close(self) -> None:
        pass
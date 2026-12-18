import json
import os
from dataclasses import replace
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .agent import FORMAT, INSTRUCTIONS, parse_action


PROVIDER = "Gemini Developer API"
API_COST_BASIS = "Gemini Standard paid-tier equivalent; free-tier requests within quota cost $0"


def default_config(config):
    return replace(
        config,
        model="gemini-3.5-flash-lite",
        reasoning_effort="minimal",
        input_usd_per_million=0.30,
        cached_input_usd_per_million=0.03,
        output_usd_per_million=2.50,
    )


class GeminiModel:
    def __init__(self, config, ledger=None):
        self.config = config
        self.ledger = ledger
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise RuntimeError("GEMINI_API_KEY is not set in this terminal")

    def __call__(self, prompt, _turn):
        body = {
            "systemInstruction": {"parts": [{"text": INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": FORMAT["schema"],
                "maxOutputTokens": self.config.max_output_tokens,
                "thinkingConfig": {"thinkingLevel": self.config.reasoning_effort.upper()},
            },
        }
        data = json.dumps(body, ensure_ascii=False).encode()
        call_id = self.ledger.reserve(len(data) + 512) if self.ledger is not None else None
        request = Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.model}:generateContent",
            data=data,
            headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as error:
            if call_id is not None and 400 <= error.code < 500 and error.code != 408:
                self.ledger.release(call_id)
            detail = error.read(4096).decode(errors="replace")
            if error.code == 429:
                raise RuntimeError(
                    "Gemini rate limit or quota reached (HTTP 429). "
                    f"Retry the same command once quota is available.\n{detail}"
                ) from error
            raise RuntimeError(f"Gemini HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Gemini request failed: {error}") from error

        metadata = {
            "response_id": result.get("responseId"),
            "model": result.get("modelVersion") or self.config.model,
        }
        if call_id is not None:
            metadata["call_id"] = call_id
        usage = result.get("usageMetadata") or {}
        if "promptTokenCount" in usage:
            metadata["usage"] = {
                "input_tokens": usage["promptTokenCount"],
                "input_tokens_details": {"cached_tokens": usage.get("cachedContentTokenCount", 0)},
                "output_tokens": usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
            }
            if call_id is not None:
                self.ledger.settle(call_id, metadata["usage"])

        candidates = result.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        reason = candidate.get("finishReason")
        if reason == "MAX_TOKENS":
            previous = json.loads(prompt).get("previous_solution", "")
            return {"action": "finish", "solution": previous}, {
                **metadata, "stop_reason": "output_token_limit",
            }
        if reason != "STOP":
            reason = reason or (result.get("promptFeedback") or {}).get("blockReason")
            raise RuntimeError(f"Gemini did not complete a coding action: {reason or 'no candidate'}")
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        return parse_action(text), metadata

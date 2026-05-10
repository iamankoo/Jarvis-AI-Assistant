from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Protocol
from urllib import error, request

from jarvis.config import JarvisSettings
from jarvis.core.models import LanguageStyle


logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """Raised when a provider call fails."""


@dataclass(slots=True)
class ModelRequest:
    system_prompt: str
    user_prompt: str
    context: list[str] = field(default_factory=list)
    style: LanguageStyle = LanguageStyle.ENGLISH
    model: str | None = None
    temperature: float = 0.35


class Provider(Protocol):
    name: str

    def is_configured(self) -> bool:
        ...

    def generate(self, payload: ModelRequest) -> str:
        ...


class MockProvider:
    name = "mock"

    def is_configured(self) -> bool:
        return True

    def generate(self, payload: ModelRequest) -> str:
        prompt = payload.user_prompt.lower()
        if "schedule" in prompt:
            return "I can help prepare your schedule. Share your meetings or connect a calendar plugin and I will assemble a focused daily brief."
        if "open" in prompt or "search" in prompt:
            return "Automation intent prepared successfully."
        if payload.style == LanguageStyle.HINGLISH:
            return "Samajh gaya boss. Main context aur memory use karke best response prepare kar raha hoon."
        if payload.style == LanguageStyle.HINDI:
            return "\u0938\u092e\u091d \u0917\u092f\u093e \u0938\u0930\u0964 \u092e\u0948\u0902 \u0938\u0902\u0926\u0930\u094d\u092d \u0914\u0930 \u092e\u0947\u092e\u094b\u0930\u0940 \u0915\u093e \u0909\u092a\u092f\u094b\u0917 \u0915\u0930\u0915\u0947 \u0938\u0930\u094d\u0935\u0936\u094d\u0930\u0947\u0937\u094d\u0920 \u0909\u0924\u094d\u0924\u0930 \u0924\u0948\u092f\u093e\u0930 \u0915\u0930 \u0930\u0939\u093e \u0939\u0942\u0902\u0964"
        return "Understood sir. I am preparing the best possible response."


class OpenAICompatibleProvider:
    def __init__(self, name: str, *, base_url: str, api_key: str | None, model: str) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key or self.name == "ollama")

    def generate(self, payload: ModelRequest) -> str:
        if not self.is_configured():
            raise ProviderError(f"{self.name} is not configured")

        messages = [{"role": "system", "content": payload.system_prompt}]
        for context_item in payload.context:
            messages.append({"role": "system", "content": context_item})
        messages.append({"role": "user", "content": payload.user_prompt})

        raw = _post_json(
            url=f"{self.base_url}/chat/completions",
            body={
                "model": payload.model or self.model,
                "messages": messages,
                "temperature": payload.temperature,
            },
            headers={
                "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
            },
        )
        try:
            return raw["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name} returned an unexpected response") from exc


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str | None, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, payload: ModelRequest) -> str:
        if not self.api_key:
            raise ProviderError("gemini is not configured")

        raw = _post_json(
            url=f"https://generativelanguage.googleapis.com/v1beta/models/{payload.model or self.model}:generateContent?key={self.api_key}",
            body={
                "systemInstruction": {"parts": [{"text": payload.system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": _join_context(payload)}]}],
                "generationConfig": {"temperature": payload.temperature},
            },
        )
        try:
            return raw["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("gemini returned an unexpected response") from exc


class AnthropicProvider:
    name = "claude"

    def __init__(self, api_key: str | None, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, payload: ModelRequest) -> str:
        if not self.api_key:
            raise ProviderError("claude is not configured")

        raw = _post_json(
            url="https://api.anthropic.com/v1/messages",
            body={
                "model": payload.model or self.model,
                "system": payload.system_prompt,
                "max_tokens": 300,
                "temperature": payload.temperature,
                "messages": [{"role": "user", "content": _join_context(payload)}],
            },
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        try:
            return raw["content"][0]["text"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("claude returned an unexpected response") from exc


def _join_context(payload: ModelRequest) -> str:
    if not payload.context:
        return payload.user_prompt
    return "\n".join([*payload.context, payload.user_prompt])


def _post_json(url: str, body: dict[str, object], headers: dict[str, str] | None = None) -> dict[str, object]:
    encoded = json.dumps(body).encode("utf-8")
    base_headers = {"Content-Type": "application/json"}
    for key, value in (headers or {}).items():
        if value:
            base_headers[key] = value

    req = request.Request(url=url, data=encoded, headers=base_headers, method="POST")
    try:
        with request.urlopen(req, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="ignore")
        raise ProviderError(f"HTTP {exc.code} from provider: {details}") from exc
    except error.URLError as exc:
        raise ProviderError(f"Provider request failed: {exc.reason}") from exc


class ModelRouter:
    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.providers: dict[str, Provider] = {
            "mock": MockProvider(),
            "openai": OpenAICompatibleProvider(
                "openai",
                base_url="https://api.openai.com/v1",
                api_key=settings.openai_api_key,
                model=settings.openai_model,
            ),
            "groq": OpenAICompatibleProvider(
                "groq",
                base_url="https://api.groq.com/openai/v1",
                api_key=settings.groq_api_key,
                model=settings.groq_model,
            ),
            "ollama": OpenAICompatibleProvider(
                "ollama",
                base_url=settings.ollama_base_url,
                api_key=None,
                model=settings.ollama_model,
            ),
            "gemini": GeminiProvider(settings.gemini_api_key, settings.gemini_model),
            "claude": AnthropicProvider(settings.anthropic_api_key, settings.anthropic_model),
        }

    def provider_order(self, require_local: bool = False) -> list[str]:
        if require_local or self.settings.local_only_mode:
            return ["ollama", "mock"]
        order = [self.settings.default_provider, *self.settings.fallback_providers]
        deduped: list[str] = []
        for item in order:
            if item not in deduped:
                deduped.append(item)
        return deduped

    async def generate(self, payload: ModelRequest, *, require_local: bool = False) -> tuple[str, str]:
        last_error: ProviderError | None = None
        for name in self.provider_order(require_local=require_local):
            provider = self.providers.get(name)
            if provider is None or not provider.is_configured():
                continue
            try:
                text = await asyncio.to_thread(provider.generate, payload)
                return text, name
            except ProviderError as exc:
                last_error = exc
                logger.warning("Provider %s failed: %s", name, exc)

        if last_error:
            logger.warning("Falling back to mock provider after failures: %s", last_error)
        text = self.providers["mock"].generate(payload)
        return text, "mock"

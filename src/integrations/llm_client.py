from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values


@dataclass(slots=True)
class LLMClient:
    api_key: str
    base_url: str
    model: str
    timeout: float = 30.0
    _chat_model: Any | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_env(cls, env_path: str = ".env", *, timeout: float = 30.0) -> "LLMClient":
        values = dotenv_values(env_path)
        api_key = str(values.get("MODEL_API_KEY") or "").strip()
        base_url = str(values.get("MODEL_URL") or "").strip()
        model = str(values.get("MODEL") or "").strip()

        missing: list[str] = []
        if not api_key:
            missing.append("MODEL_API_KEY")
        if not base_url:
            missing.append("MODEL_URL")
        if not model:
            missing.append("MODEL")
        if missing:
            raise ValueError(f"Missing required env variables: {', '.join(missing)}")

        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("MODEL_URL must start with http:// or https://")

        return cls(api_key=api_key, base_url=base_url.rstrip("/"), model=model, timeout=timeout)

    def build_chat_model(self) -> Any:
        if self._chat_model is not None:
            return self._chat_model

        try:
            from langchain_openai import ChatOpenAI
        except ImportError as error:  # pragma: no cover - dependency-level failure
            raise RuntimeError(
                "langchain-openai is required. Install dependency: pip install langchain-openai"
            ) from error

        self._chat_model = ChatOpenAI(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )
        return self._chat_model

    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
        return self.build_chat_model().bind_tools(*args, **kwargs)

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self.build_chat_model().invoke(*args, **kwargs)

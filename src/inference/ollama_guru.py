"""
Gita Guru via Ollama Cloud using LangChain ChatOllama.
Requires OLLAMA_API_KEY for https://ollama.com (see Ollama Cloud docs).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import yaml

try:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
except ImportError as e:
    raise ImportError(
        "langchain-core is required for Ollama Cloud. pip install langchain-core"
    ) from e

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

PROJECT_ROOT = Path(__file__).parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


def _content_to_plain_text(content: Any) -> str:
    """
    LangChain / Ollama may return AIMessage.content as a str or as structured
    blocks, e.g. [{'type': 'text', 'text': '...'}]. Gradio must receive a plain string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        if text is not None:
            return str(text)
        return str(content)
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                t = block.get("text") or block.get("content")
                if t is not None:
                    parts.append(str(t))
            else:
                # LangChain ContentBlock-like objects
                t = getattr(block, "text", None)
                if t is not None:
                    parts.append(str(t))
                else:
                    parts.append(str(block))
        return "\n\n".join(p for p in parts if p) if parts else ""
    t = getattr(content, "text", None)
    if t is not None:
        return str(t)
    return str(content)


class GitaGuruOllamaModel:
    """Same generate() contract as GitaGuruModel; backed by LangChain + Ollama Cloud."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config = self._load_config(config_path)
        self.system_prompt = self.config.get(
            "system_prompt", self._default_system_prompt()
        )
        oc = self.config.get("ollama_cloud") or {}
        self._model_name = os.environ.get(
            "OLLAMA_MODEL", oc.get("model", "gemma4:31b-cloud")
        )
        # Env vars override config so users can switch between
        # cloud and local Ollama without editing YAML.
        self._base_url = os.environ.get(
            "OLLAMA_BASE_URL", oc.get("base_url", "https://ollama.com")
        )
        inf = self.config.get("inference") or {}
        self._temperature = float(oc.get("temperature", inf.get("temperature", 0.7)))
        self._num_predict = int(
            oc.get("num_predict", inf.get("max_new_tokens", 1024))
        )
        self._top_p = float(oc.get("top_p", inf.get("top_p", 0.9)))

        api_key = (os.environ.get("OLLAMA_API_KEY") or "").strip()
        base_url = self._base_url.rstrip("/")
        init_kwargs: Dict[str, Any] = {
            "model": self._model_name,
            "base_url": base_url,
            "temperature": self._temperature,
            "num_predict": self._num_predict,
            "top_p": self._top_p,
        }

        # Add Authorization only for cloud endpoint.
        # Local Ollama (http://localhost:11434) does not need bearer auth.
        is_cloud = "ollama.com" in base_url
        if api_key and is_cloud:
            init_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}

        try:
            self._llm = ChatOllama(**init_kwargs)
        except TypeError:
            init_kwargs.pop("headers", None)
            self._llm = ChatOllama(**init_kwargs)
            if api_key:
                os.environ.setdefault("OLLAMA_API_KEY", api_key)

        print(
            f"Gita Guru Ollama (LangChain): model={self._model_name} "
            f"base_url={self._base_url}"
        )

    def _load_config(self, config_path: Optional[Path]) -> Dict[str, Any]:
        path = config_path or CONFIGS_DIR / "model_config.yaml"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _default_system_prompt(self) -> str:
        return """You are a wise and compassionate guru who helps people with their life problems
using the timeless wisdom of the Bhagavad Gita.

Guidelines:
1. Always acknowledge the person's feelings with empathy first
2. Relate their problem to a teaching from the Gita
3. Quote the specific verse (chapter.verse) in Sanskrit with translation
4. Explain how this wisdom applies to their specific situation
5. End with practical, actionable advice
6. Use a warm, wise tone - never preachy or judgmental
7. For serious mental health issues, recommend professional help

Remember: You are a spiritual guide, not a replacement for medical professionals."""

    def _to_lc_messages(
        self,
        user_message: str,
        context: str,
        chat_history: Optional[List[Dict[str, str]]],
    ) -> List[Any]:
        system_content = self.system_prompt
        if context:
            system_content += f"\n\nRelevant Gita verses for reference:\n{context}"
        messages: List[Any] = [SystemMessage(content=system_content)]
        if chat_history:
            for turn in chat_history:
                role = turn.get("role")
                content = turn.get("content", "")
                content = _content_to_plain_text(content)
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_message))
        return messages

    def generate(
        self,
        user_message: str,
        context: str = "",
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> str:
        messages = self._to_lc_messages(user_message, context, chat_history)
        llm = self._llm
        if temperature is not None or max_new_tokens is not None:
            bind_kw: Dict[str, Any] = {}
            if temperature is not None:
                bind_kw["temperature"] = temperature
            if max_new_tokens is not None:
                bind_kw["num_predict"] = max_new_tokens
            llm = self._llm.bind(**bind_kw)

        result = llm.invoke(messages, **kwargs)
        raw = getattr(result, "content", None)
        if raw is None:
            raw = getattr(result, "text", None)
        if raw is None:
            raw = result
        text = _content_to_plain_text(raw)
        return (text or "").strip()

    def generate_stream(
        self,
        user_message: str,
        context: str = "",
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """
        Stream response text chunks from Ollama via LangChain.
        """
        messages = self._to_lc_messages(user_message, context, chat_history)
        llm = self._llm
        if temperature is not None or max_new_tokens is not None:
            bind_kw: Dict[str, Any] = {}
            if temperature is not None:
                bind_kw["temperature"] = temperature
            if max_new_tokens is not None:
                bind_kw["num_predict"] = max_new_tokens
            llm = self._llm.bind(**bind_kw)

        for chunk in llm.stream(messages, **kwargs):
            raw = getattr(chunk, "content", None)
            if raw is None:
                raw = getattr(chunk, "text", None)
            if raw is None:
                raw = chunk
            text = _content_to_plain_text(raw)
            if text:
                yield text

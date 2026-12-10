import json
import os
from typing import Any, Dict, Optional
import urllib.request
import urllib.error


class LLMClient:
    """
    Універсальний клієнт для LLM API (OpenAI-сумісний REST API або Google Gemini API)
    із автоматичним fallback-режимом (детермінований шаблонний генератор),
    якщо API-ключ не задано. Це гарантує працездатність прототипу за будь-яких умов.
    """

    def __init__(self, provider: str = "auto", model: Optional[str] = None):
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

        if provider == "auto":
            if self.gemini_key:
                self.provider = "gemini"
            elif self.openai_key:
                self.provider = "openai"
            else:
                self.provider = "offline_fallback"
        else:
            self.provider = provider

        if model:
            self.model = model
        elif self.provider == "gemini":
            self.model = "gemini-3.6-flash"
        elif self.provider == "openai":
            self.model = "gpt-4o-mini"
        else:
            self.model = "deterministic-analyst-engine-v1"

    def generate_json(self, system_prompt: str, user_prompt: str, fallback_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Викликає LLM із вимогою повернути валідний JSON (Structured Output)."""
        if self.provider == "offline_fallback":
            return fallback_payload

        try:
            if self.provider == "openai":
                return self._call_openai_json(system_prompt, user_prompt)
            elif self.provider == "gemini":
                return self._call_gemini_json(system_prompt, user_prompt)
        except Exception as exc:
            fallback_payload["_llm_warning"] = f"LLM API fallback активовано через помилку: {exc}"
            return fallback_payload

        return fallback_payload

    def _call_openai_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.openai_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)

    def _call_gemini_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.gemini_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
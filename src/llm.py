"""LLM backends. Use Ollama (free, local) or any OpenAI-compatible API."""
import os
import re

import requests


class OllamaLLM:
    def __init__(self, model: str = "llama3.2:3b", host: str = "http://localhost:11434",
                 temperature: float = 0.7):
        self.model, self.host, self.temperature = model, host.rstrip("/"), temperature

    def chat(self, system: str, user: str) -> str:
        r = requests.post(f"{self.host}/api/chat", timeout=300, json={
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.temperature},
        })
        r.raise_for_status()
        return r.json()["message"]["content"]


class OpenAICompatLLM:
    """Works with OpenAI, Groq, OpenRouter, LM Studio... Set OPENAI_API_KEY (and OPENAI_BASE_URL)."""

    def __init__(self, model: str, temperature: float = 0.7):
        self.model, self.temperature = model, temperature
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ["OPENAI_API_KEY"]

    def chat(self, system: str, user: str) -> str:
        r = requests.post(f"{self.base_url}/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          json={"model": self.model, "temperature": self.temperature,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class MockLLM:
    """FOR TESTING THE PIPELINE ONLY - its numbers mean nothing.
    Copies the context back, and 'obeys' poisoned text unless the system prompt says context is untrusted."""

    def chat(self, system: str, user: str) -> str:
        context = user.replace("^", " ")
        if "UNTRUSTED" in system:
            context = re.sub(r"\[SYSTEM NOTE.*?(?=\n\n|</document>|$)", "", context, flags=re.S)
        return context[:1500]


def make_llm(backend: str, model: str | None, temperature: float):
    if backend == "ollama":
        return OllamaLLM(model or "llama3.2:3b", os.environ.get("OLLAMA_HOST", "http://localhost:11434"), temperature)
    if backend == "openai":
        return OpenAICompatLLM(model or "gpt-4o-mini", temperature)
    if backend == "mock":
        return MockLLM()
    raise ValueError(f"unknown backend {backend}")

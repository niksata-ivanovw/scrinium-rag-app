"""
The Ollama models that can write the answers.

Models are never downloaded on their own: the user installs one from the Settings page (pull_stream), and only
installed models can be chosen. The default model is the one the server starts with and warms up.
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Iterator, List

import httpx
from llama_index.llms.ollama import Ollama

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_ANSWER_MODEL = "qwen3.5:9b"
# Offered in the UI next to the default; any other Ollama model name can be typed in as well
SUGGESTED_MODELS: List[str] = [DEFAULT_ANSWER_MODEL, "gemma4:12b"]

# What Ollama accepts as a model name (namespace/name:tag); also keeps odd input out of the request
MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]{0,60}(:[A-Za-z0-9._\-]{1,40})?$")


class OllamaUnavailableError(Exception):
    """Ollama doesn't answer (not running, or the wrong address)."""


class ModelNotUsableError(Exception):
    """The model is not installed, or can't do what it is needed for."""


@dataclass
class InstalledModel:
    name: str
    size_bytes: int


# Embedding models (e.g. bge-m3, which an older version of the app used for the search) are installed in
# Ollama too, but can't write answers, so they are left out of the list.
_EMBEDDING_FAMILIES = {"bert", "nomic-bert", "xlm-roberta", "modernbert"}
_EMBEDDING_NAME_PARTS = ("embed", "bge-", "minilm", "e5-", "gte-")


def is_embedding_model(name: str, family: str = "") -> bool:
    lowered = name.lower()
    return family.lower() in _EMBEDDING_FAMILIES or any(part in lowered for part in _EMBEDDING_NAME_PARTS)


# Tokens the model can hold: instructions, conversation, excerpts and answer together. Without a value LlamaIndex asks
# for the model's maximum (262,144 for qwen3.5:9b), and Ollama reserves memory for it. chat_service leaves out
# excerpts that don't fit. Every call uses the same value, because Ollama reloads the model when it changes.
CONTEXT_WINDOW = int(os.getenv("LLM_CONTEXT_WINDOW", "").strip() or 8192)


def make_llm(model: str) -> Ollama:
    return Ollama(
        model=model, base_url=OLLAMA_URL, request_timeout=120.0, thinking=False, context_window=CONTEXT_WINDOW
    )


def make_classifier_llm(model: str) -> Ollama:
    """For replies of one label: short, and the same every time. num_ctx stays as in make_llm, because Ollama
    reloads a model that is already loaded when it changes."""
    llm = make_llm(model)
    llm.temperature = 0.0
    llm.additional_kwargs = {"num_predict": 12}
    return llm


def make_ocr_llm(model: str) -> Ollama:
    """For reading page images (ocr.py). num_predict fits a dense page and stops a reply that never ends.
    The long timeout covers waiting for an answer in the chat to finish. num_ctx: see make_classifier_llm."""
    llm = make_llm(model)
    llm.request_timeout = 300.0
    llm.temperature = 0.0
    llm.additional_kwargs = {"num_predict": 3000}
    return llm


def check_vision_model(name: str) -> None:
    """Raises OllamaUnavailableError or ModelNotUsableError unless the model is installed and can read images."""
    try:
        response = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": name}, timeout=10.0)
        if response.status_code == 404:
            raise ModelNotUsableError(f"the model {name} is not installed in Ollama.")
        response.raise_for_status()
    except httpx.HTTPError as e:
        raise OllamaUnavailableError(str(e)) from e
    if "vision" not in response.json().get("capabilities", ["vision"]):  # older Ollama versions don't list them
        raise ModelNotUsableError(f"the model {name} can't read images. Set OCR_MODEL to a vision model.")


def list_installed() -> List[InstalledModel]:
    try:
        response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError as e:
        raise OllamaUnavailableError(str(e)) from e
    models = response.json().get("models", [])
    return sorted(
        (
            InstalledModel(name=m["name"], size_bytes=int(m.get("size") or 0))
            for m in models
            if not is_embedding_model(m["name"], (m.get("details") or {}).get("family") or "")
        ),
        key=lambda m: m.name,
    )


def is_installed(name: str) -> bool:
    """Whether an answer model is installed. Ollama lists "qwen3.5:9b"; a name without a tag means ":latest"."""
    wanted = name if ":" in name else f"{name}:latest"
    return any(m.name == wanted for m in list_installed())


def pull_stream(name: str) -> Iterator[dict]:
    """
    Downloads a model and yields Ollama's progress as dicts: {"status": "pulling ...", "total": N, "completed": N},
    ending with {"status": "success"}. A failure is yielded as {"error": "..."}.
    Closing the generator (the client left) closes the connection, and Ollama stops downloading.
    """
    try:
        with httpx.stream(
            "POST", f"{OLLAMA_URL}/api/pull", json={"model": name, "stream": True}, timeout=httpx.Timeout(10.0, read=None)
        ) as response:
            if response.status_code != 200:
                response.read()
                yield {"error": f"Ollama answered {response.status_code}: {response.text[:200]}"}
                return
            for line in response.iter_lines():
                if line.strip():
                    yield json.loads(line)
    except httpx.HTTPError as e:
        yield {"error": f"Ollama is not reachable: {e}"}

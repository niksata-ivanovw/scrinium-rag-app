"""
ocr.py - reads scanned PDF pages with a local vision model in Ollama.

The PDF parser calls it only for pages that are an image without usable text (parsers/pdf_parser.py), one page at
a time. Expect 20-50 seconds per page on a Mac.

A vision model fails differently from classic OCR: on a page it can't read (upside down, for example) it often
repeats the same sentence until it is stopped. Such a reply is never used. The page is turned and read again; if
no direction works, it is left out and a warning is logged.

What this can't see is a fluent but wrong reply: single words, mostly names, can be misread without any sign of it.
"""
import io
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Mapping, Optional

from llama_index.core.llms import LLM, ChatMessage, ImageBlock, MessageRole, TextBlock
from PIL import Image

from app.services.llm_models import (
    DEFAULT_ANSWER_MODEL,
    ModelNotUsableError,
    OllamaUnavailableError,
    check_vision_model,
    make_ocr_llm,
)

logger = logging.getLogger("rag.ocr")

# "Copy the whole text of the image word for word, line by line. Don't translate, summarise, correct or add anything.
# Return only the text." Written in Bulgarian because most documents are; the model keeps the page's own language.
OCR_PROMPT = (
    "Препиши дословно целия текст от изображението, ред по ред. "
    "Не превеждай, не обобщавай, не поправяй и не добавяй нищо. Върни само текста."
)

# "Is there text (letters or digits) in the image? Answer with one word only: yes or no."
HAS_TEXT_PROMPT = "Има ли текст (букви или цифри) в изображението? Отговори само с една дума: да или не."

# For a blank page or a photo the model writes something like "The image is blank". A reply shorter than this (in
# characters) is therefore only used if the model also says that there is text.
SHORT_REPLY = 500

# Tried in this order, in degrees. Sideways pages are usually read correctly as they are.
ANGLES = (0, 180, 90, 270)


class OcrError(Exception):
    """The scanned pages of a file can't be read now: Ollama is down, or the OCR model is missing or can't see."""


@dataclass(frozen=True)
class OcrConfig:
    enabled: bool = True
    model: str = DEFAULT_ANSWER_MODEL


def config_from_env(env: Mapping[str, str] = os.environ) -> OcrConfig:
    return OcrConfig(
        enabled=env.get("OCR_ENABLED", "1").strip().lower() not in ("0", "false", "no"),
        model=env.get("OCR_MODEL", "").strip() or DEFAULT_ANSWER_MODEL,
    )


# --- replies that must not be used ------------------------------------------------------------------------

_GRAM = 8  # words
_TAIL = 200  # words
_CHECK_EVERY = 400  # characters


def _repeated_share(words: List[str]) -> float:
    """Which part of the 8-word sequences occurred before. Sequences of few different words don't count: they are
    normal in tables ("0,00 лв. 0,00 лв.")."""
    grams = [tuple(words[i:i + _GRAM]) for i in range(len(words) - _GRAM + 1)]
    grams = [g for g in grams if len(set(g)) >= 5 and sum(w.isalpha() for w in g) >= 4]
    return 1 - len(set(grams)) / len(grams) if len(grams) >= 40 else 0.0


def is_looping(text: str) -> bool:
    """Whether the model is repeating itself: at the end of the text so far, or in much of the whole."""
    words = re.findall(r"\w+", text.lower())
    return _repeated_share(words[-_TAIL:]) > 0.5 or _repeated_share(words) > 0.3


# --- reading a page ---------------------------------------------------------------------------------------

def _message(prompt: str, image: Image.Image) -> ChatMessage:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return ChatMessage(
        role=MessageRole.USER,
        blocks=[TextBlock(text=prompt), ImageBlock(image=buffer.getvalue(), image_mimetype="image/png")],
    )


class PageReader:
    """Reads page images with one model. The model is checked once, before the first page."""

    def __init__(self, config: OcrConfig, llm: Optional[LLM] = None):
        self.config = config
        self.llm = llm or make_ocr_llm(config.model)
        self._checked = False

    def _check_model(self) -> None:
        if self._checked:
            return
        try:
            check_vision_model(self.config.model)
        except OllamaUnavailableError as e:
            raise OcrError("This PDF has scanned pages, and Ollama, which reads them, is not running. "
                           "Start Ollama and upload the file again.") from e
        except ModelNotUsableError as e:
            raise OcrError(f"This PDF has scanned pages, and they can't be read: {e}") from e
        self._checked = True

    def _read_once(self, image: Image.Image) -> Optional[str]:
        """The text, or None for a reply that must not be used. Streamed, so a loop is stopped early: left alone it
        runs for minutes, and questions in the chat wait for the same model."""
        text, checked, finished, stream = "", 0, None, None
        try:
            stream = self.llm.stream_chat([_message(OCR_PROMPT, image)])
            for part in stream:
                text = part.message.content or ""
                finished = (part.raw or {}).get("done_reason") or finished
                if len(text) - checked >= _CHECK_EVERY:
                    checked = len(text)
                    if is_looping(text):
                        logger.info("The model repeats itself; stopped after %d characters", len(text))
                        return None
        except Exception as e:
            raise OcrError(f"Reading a scanned page with {self.config.model} failed: {e}") from e
        finally:
            if stream is not None:
                stream.close()  # closes the connection, and Ollama stops generating
        if finished != "stop":
            logger.info("The reply is not complete (%s)", finished)
            return None
        return None if is_looping(text) else text.strip()

    def _has_text(self, image: Image.Image) -> bool:
        try:
            answer = self.llm.chat([_message(HAS_TEXT_PROMPT, image)]).message.content or ""
        except Exception as e:
            raise OcrError(f"Reading a scanned page with {self.config.model} failed: {e}") from e
        return not re.match(r"\W*(не|no)\b", answer.lower())

    def read(self, image: Image.Image, name: str = "page") -> Optional[str]:
        """The text of a page ("" if there is none), or None if it couldn't be read in any direction."""
        self._check_model()
        for angle in ANGLES:
            turned = image.rotate(angle, expand=True) if angle else image
            text = self._read_once(turned)
            if text is not None:
                if text and len(text) < SHORT_REPLY and not self._has_text(turned):
                    text = ""
                logger.info("%s: %d characters%s", name, len(text), f", turned by {angle} degrees" if angle else "")
                return text
        logger.warning("%s could not be read in any direction; it is left out", name)
        return None


def build_page_reader(config: OcrConfig) -> Optional[PageReader]:
    """None when OCR is off: scanned pages are then skipped."""
    return PageReader(config) if config.enabled else None

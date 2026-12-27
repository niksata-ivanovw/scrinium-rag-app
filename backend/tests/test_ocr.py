"""Scanned PDF pages: which pages are read, what happens to a bad reply, and errors. With a fake Ollama."""
import io

import httpx
import pypdfium2 as pdfium
import pytest
from fastapi import HTTPException, UploadFile
from llama_index.core.llms import ChatMessage, ChatResponse, CustomLLM, LLMMetadata, MessageRole
from PIL import Image

from app.routers import upload
from app.services import ocr
from app.services.ingestion_service import IngestionService
from app.services.ocr import OcrConfig, OcrError, PageReader, config_from_env, is_looping
from app.services.parsers import read_blocks
from app.services.parsers.ocr_text import text_to_blocks

SENTENCE = "The museum opened in 1907 and keeps more than four thousand objects from the region. "
PAGE_TEXT = "History\n" + SENTENCE + "It was closed during the war and opened again ten years later."
LOOP = "Обитава тропически и умерени води, често срещан в около 5 m. " * 60


class FakeVisionLLM(CustomLLM):
    """Gives the replies in order: a text, a (text, done_reason) pair or an exception. Keeps the images it got."""
    replies: list = []
    images: list = []
    streamed: list = []
    has_text: str = "да"

    @property
    def metadata(self):
        return LLMMetadata(context_window=8192)

    def complete(self, prompt, formatted=False, **kwargs):
        raise NotImplementedError

    def stream_complete(self, prompt, formatted=False, **kwargs):
        raise NotImplementedError

    def chat(self, messages, **kwargs):
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=self.has_text))

    def stream_chat(self, messages, **kwargs):
        self.images.append(Image.open(messages[0].blocks[1].resolve_image()).copy())
        reply = self.replies[len(self.images) - 1]
        if isinstance(reply, Exception):
            raise reply
        text, reason = reply if isinstance(reply, tuple) else (reply, "stop")

        def parts():
            for end in list(range(100, len(text), 100)) + [len(text)]:
                self.streamed.append(end)
                yield ChatResponse(
                    message=ChatMessage(role=MessageRole.ASSISTANT, content=text[:end]),
                    raw={"done_reason": reason if end == len(text) else None},
                )
        return parts()


@pytest.fixture(autouse=True)
def model_installed(monkeypatch):
    monkeypatch.setattr(ocr, "check_vision_model", lambda name: None)


def reader(*replies) -> PageReader:
    return PageReader(OcrConfig(), FakeVisionLLM(replies=list(replies), images=[], streamed=[]))


def scan_image(size=(850, 1100)) -> Image.Image:
    """A page with a black mark in the top left corner, to see how it was turned."""
    image = Image.new("RGB", size, "white")
    image.paste("black", (0, 0, 100, 100))
    return image


def text_page(text: str) -> bytes:
    """A one-page PDF with real text."""
    lines = [text[i:i + 80] for i in range(0, len(text), 80)]
    return page_with("BT /F1 11 Tf 50 740 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET")


def outlined_page(letters: int) -> bytes:
    """A one-page PDF with `letters` curved shapes, as when text is exported as outlines: no text and no image."""
    return page_with(" ".join(
        f"{50 + i % 40 * 12} {700 - i // 40 * 14} m {58 + i % 40 * 12} {710 - i // 40 * 14} "
        f"{58 + i % 40 * 12} {700 - i // 40 * 14} {50 + i % 40 * 12} {706 - i // 40 * 14} c f" for i in range(letters)))


def page_with(content: str) -> bytes:
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF".encode()


def scan_page(size=(850, 1100), resolution=100) -> bytes:
    buffer = io.BytesIO()
    scan_image(size).save(buffer, "PDF", resolution=resolution)
    return buffer.getvalue()


def pdf_file(tmp_path, *pages: bytes) -> str:
    target = pdfium.PdfDocument.new()
    for page in pages:
        target.import_pages(pdfium.PdfDocument(page))
    path = tmp_path / "file.pdf"
    target.save(str(path))
    target.close()
    return str(path)


# --- which pages are read ---------------------------------------------------------------------------------

def test_pdf_with_text_is_not_sent_to_the_model(tmp_path):
    path = pdf_file(tmp_path, text_page(SENTENCE), text_page(SENTENCE))
    page_reader = reader()
    assert read_blocks(path, page_reader) == read_blocks(path) != []
    assert page_reader.llm.images == []


def test_scanned_page_is_read(tmp_path):
    page_reader = reader(PAGE_TEXT)
    blocks = read_blocks(pdf_file(tmp_path, scan_page()), page_reader)
    assert blocks[0] == ("para", "History", "Heading")
    assert blocks[1][1].startswith("The museum opened in 1907")
    assert page_reader.llm.images[0].size == (850, 1100)  # its own resolution


def test_page_with_letters_drawn_as_shapes_is_read(tmp_path):
    page_reader = reader(PAGE_TEXT)
    blocks = read_blocks(pdf_file(tmp_path, outlined_page(300)), page_reader)
    assert blocks[0] == ("para", "History", "Heading")
    assert 1590 <= max(page_reader.llm.images[0].size) <= 1601


def test_few_shapes_without_text_are_not_sent_to_the_model(tmp_path):
    page_reader = reader()
    assert read_blocks(pdf_file(tmp_path, outlined_page(10)), page_reader) == []
    assert page_reader.llm.images == []


def test_big_scan_is_shrunk(tmp_path):
    page_reader = reader(PAGE_TEXT)
    read_blocks(pdf_file(tmp_path, scan_page((2550, 3300), 300)), page_reader)
    assert 1590 <= max(page_reader.llm.images[0].size) <= 1601


def test_mixed_pdf_keeps_its_text_and_the_page_order(tmp_path):
    path = pdf_file(tmp_path, text_page("First page. " * 10), scan_page(), text_page("Third page. " * 10))
    page_reader = reader("The second page is a scan.")
    texts = [text for _, text, _ in read_blocks(path, page_reader)]
    assert len(page_reader.llm.images) == 1
    assert [t.split(" page")[0] for t in texts] == ["First", "The second", "Third"]


def test_without_a_reader_scanned_pages_are_skipped(tmp_path):
    assert read_blocks(pdf_file(tmp_path, scan_page())) == []


def test_paragraph_goes_on_across_scanned_pages(tmp_path):
    path = pdf_file(tmp_path, scan_page(), scan_page())
    blocks = read_blocks(path, reader("Банката е приватизирана през 2003 година, когато е купена", "от унгарската банка ОТП Банк."))
    assert [b[1] for b in blocks] == ["Банката е приватизирана през 2003 година, когато е купена от унгарската банка ОТП Банк."]


# --- bad replies ------------------------------------------------------------------------------------------

def test_looping_page_is_turned_and_read_again():
    page_reader = reader(LOOP, PAGE_TEXT)
    assert page_reader.read(scan_image()) == PAGE_TEXT
    first, second = page_reader.llm.images
    assert first.getpixel((10, 10)) == (0, 0, 0)
    assert second.getpixel((840, 1090)) == (0, 0, 0)  # upside down
    assert len(LOOP) not in page_reader.llm.streamed  # the loop was stopped early


def test_reply_cut_at_the_length_limit_is_not_used():
    page_reader = reader((PAGE_TEXT, "length"), PAGE_TEXT)
    assert page_reader.read(scan_image()) == PAGE_TEXT
    assert len(page_reader.llm.images) == 2


def test_page_is_left_out_when_no_direction_works(tmp_path, caplog):
    path = pdf_file(tmp_path, scan_page(), scan_page())
    page_reader = reader(LOOP, LOOP, LOOP, (PAGE_TEXT, "length"), "The second page is fine.")
    blocks = read_blocks(path, page_reader)
    assert [b[1] for b in blocks] == ["The second page is fine."]
    assert [i.size for i in page_reader.llm.images[:4]] == [(850, 1100), (850, 1100), (1100, 850), (1100, 850)]
    assert "page 1 of 2 could not be read" in caplog.text


def test_empty_page_is_not_retried():
    page_reader = reader("")
    assert page_reader.read(scan_image()) == ""
    assert len(page_reader.llm.images) == 1


def test_remark_about_a_blank_page_is_not_used(tmp_path):
    page_reader = reader("The image provided is completely blank.")
    page_reader.llm.has_text = "Не."
    assert read_blocks(pdf_file(tmp_path, scan_page()), page_reader) == []


@pytest.mark.parametrize("text", [
    PAGE_TEXT,
    "| Монтаж на врата | 1 бр. | 120,00 лв. | 120,00 лв. |\n" * 3 + "| 0,00 лв. | 0,00 лв. | 0,00 лв. |\n" * 60,
    " ".join(f"Член {i}. Страна номер {i} заплаща такса {i * 7} лева до ден {i + 3} на месеца." for i in range(40)),
])
def test_normal_repetition_is_not_a_loop(text):
    assert not is_looping(text)


def test_loop_after_good_text_is_found():
    good = " ".join(f"word{i} and another{i}" for i in range(300))
    assert is_looping(good + " " + LOOP)


# --- errors -----------------------------------------------------------------------------------------------

def post(status_code, body):
    return lambda url, **kwargs: httpx.Response(status_code, json=body, request=httpx.Request("POST", url))


def ollama_down(url, **kwargs):
    raise httpx.ConnectError("refused")


@pytest.mark.parametrize("answer, message", [
    (ollama_down, "Ollama, which reads them, is not running"),
    (post(404, {"error": "not found"}), "is not installed in Ollama"),
    (post(200, {"capabilities": ["completion"]}), "can't read images"),
])
def test_unusable_model_stops_the_file(monkeypatch, answer, message):
    from app.services import llm_models

    monkeypatch.setattr(ocr, "check_vision_model", llm_models.check_vision_model)
    monkeypatch.setattr(llm_models.httpx, "post", answer)
    page_reader = reader(PAGE_TEXT)
    with pytest.raises(OcrError, match=message):
        page_reader.read(scan_image())
    assert page_reader.llm.images == []


@pytest.mark.asyncio
async def test_upload_fails_with_503_and_stores_nothing(monkeypatch, tmp_path):
    path = pdf_file(tmp_path, scan_page())

    class Service(IngestionService):
        def __init__(self, db_pool, embed_model):
            super().__init__(db_pool, embed_model, OcrConfig())
            self.page_reader = reader(ConnectionError("Ollama is down"))

    monkeypatch.setattr(upload, "IngestionService", Service)
    monkeypatch.setattr(upload.document_repository, "filename_exists", lambda *a: False)
    with open(path, "rb") as f:
        # db_pool and storage are None: touching either would fail with another error (500)
        with pytest.raises(HTTPException) as error:
            await upload.handle_upload(UploadFile(f, filename="scan.pdf"), 1, None, None, None)
    assert error.value.status_code == 503
    assert "Ollama is down" in error.value.detail


def test_config():
    assert config_from_env({}) == OcrConfig(enabled=True, model="qwen3.5:9b")
    assert config_from_env({"OCR_ENABLED": "0", "OCR_MODEL": "gemma4:12b"}) == OcrConfig(False, "gemma4:12b")
    assert IngestionService(None, None, OcrConfig(enabled=False)).page_reader is None


# --- text to blocks ---------------------------------------------------------------------------------------

def test_headings_tables_and_wrapped_lines():
    text = (
        "# Регламент\n\nТочки за полуфиналите\n" + SENTENCE + "\n\n"
        "| Позиция | Точки |\n|---|---|\n| 1 | 30 |\n| 2 | 25 |\n\n"
        "Преди всяко каране всички пилоти преминават през процедура по изравня-\nване на теглото и чакат\nреда си.\n"
        "- Старт от място\n- Едно преминаване през бокса\n\n7"
    )
    assert text_to_blocks(text) == [
        ("para", "Регламент", "Heading"),
        ("para", "Точки за полуфиналите", "Heading"),
        ("para", SENTENCE.strip(), ""),
        ("table_row", "Позиция: 1; Точки: 30", ""),
        ("table_row", "Позиция: 2; Точки: 25", ""),
        ("para", "Преди всяко каране всички пилоти преминават през процедура по изравняване на теглото и чакат реда си.", ""),
        ("para", "- Старт от място", ""),
        ("para", "- Едно преминаване през бокса", ""),
    ]


def test_short_lines_stay_separate_and_are_not_headings():
    assert text_to_blocks("Име: Иван Петров\nАдрес: София\nТелефон: 02 123") == [
        ("para", "Име: Иван Петров", ""), ("para", "Адрес: София", ""), ("para", "Телефон: 02 123", ""),
    ]

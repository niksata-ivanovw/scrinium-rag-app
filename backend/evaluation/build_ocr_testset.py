"""
evaluation/build_ocr_testset.py

Builds the `bg_scan` dataset: image-only "scanned" PDFs made from the Bulgarian documents in
eval_documents/bg_wiki, one scan defect per document, with hand-written questions.

Writes (all gitignored):
    eval_documents/bg_scan/scan-NN-<defect>.pdf   no text layer; the names say nothing about the content
    evaluation/datasets/bg_scan/questions.jsonl   the format run_baseline.py reads
    evaluation/datasets/bg_scan/text/*.txt        the true text of each scan, to measure OCR errors
    evaluation/datasets/bg_scan/manifest.json     scan -> source document, defect, resolution

Every document has a different text, so a score per scan mixes the defect with the document.
The noise is seeded: a rebuild gives the same pages.

Needs LibreOffice (`soffice`) on the PATH to turn the .docx files into pages.

Usage (from backend/):
    .venv/bin/python evaluation/build_ocr_testset.py
"""
import json
import subprocess
import tempfile
from pathlib import Path

import docx
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageFilter

EVAL_DIR = Path(__file__).resolve().parent
SOURCE_DIR = EVAL_DIR.parent / "eval_documents" / "bg_wiki"
PDF_DIR = EVAL_DIR.parent / "eval_documents" / "bg_scan"
DATASET_DIR = EVAL_DIR / "datasets" / "bg_scan"

REGULATION = "РЕГЛАМЕНТ RED BUL Race-П-В final.pdf"

# (scan name, source document, dpi, JPEG quality)
SCANS = [
    ("scan-01-clean-300dpi", "Банка ДСК.docx", 300, 85),
    ("scan-02-clean-150dpi", "Сурикат.docx", 150, 85),
    ("scan-03-low-100dpi", "Египетски лешояд.docx", 100, 75),
    ("scan-04-very-low-72dpi", "Рувензори.docx", 72, 60),
    ("scan-05-skew-2deg", "Клайд Томбо.docx", 200, 80),
    ("scan-06-skew-7deg", "Лоренцо Бандини.docx", 200, 80),
    ("scan-07-rotated-90", "Пожар в Райхстага.docx", 200, 80),
    ("scan-08-rotated-180", "Тигрова акула.docx", 200, 80),
    ("scan-09-noise", "Дан Колов.docx", 200, 70),
    ("scan-10-faded", "Паметник на свободата (Шипка).docx", 200, 70),
    ("scan-11-fax-bw", "Скайлаб.docx", 200, None),
    ("scan-12-phone-photo", "Герман Титов.docx", 200, 60),
    ("scan-13-table-skew-1deg", REGULATION, 200, 80),
]

# (scan number, question, reference answer, passage of the source that holds the answer)
QUESTIONS = [
    (1, "Коя банка купува Банка ДСК при приватизацията ѝ и през коя година?",
     "Унгарската ОТП Банк, през 2003 година.",
     "Приватизирана е едва през 2003 година, когато е купена от унгарската банка ОТП Банк"),
    (1, "На кой адрес се намира централната администрация на Банка ДСК?",
     "На улица „Московска“ №19.",
     "улица „Московска“ №19"),
    (2, "Колко е дълга опашката на суриката?",
     "Около 25 cm.",
     "на опашката – около 25 cm"),
    (3, "Какъв е размахът на крилете на египетския лешояд?",
     "150 – 170 cm.",
     "размахът на крилете – 150 – 170 cm"),
    (4, "Колко е висок връх Маргарет в планината Рувензори?",
     "5109 m.",
     "най-високият връх Маргарет (Стенли) е висок 5109 m"),
    (5, "Колко астероида е открил Клайд Томбо?",
     "14 астероида.",
     "Томбо открива общо 14 астероида"),
    (6, "На коя писта Лоренцо Бандини печели единствената си победа във Формула 1?",
     "На писта-летище „Целтвег“ в Австрия (1964 г.).",
     "единствена победа на неравната писта-летище „Целтвег“"),
    (7, "Около колко часа е потушен пожарът в Райхстага?",
     "Около 23:30 ч.",
     "Пожарът е потушен около 23:30 ч."),
    (8, "Колко месеца се развиват малките на тигровата акула в тялото на женската?",
     "Около 16 месеца.",
     "Малките се развиват в тялото на женската за около 16 месеца"),
    (9, "Каква сума дарява Дан Колов на цар Борис III и за какво?",
     "500 000 лв. за закупуването на първия самолет на българските пощи.",
     "Дарява 500 000 лв. на цар Борис III за закупуването на първия самолет на българските пощи"),
    (10, "От колко отделни парчета е сглобен месинговият лъв на Паметника на свободата?",
     "От 53 парчета.",
     "сглобен от 53 отделни парчета"),
    (11, "Колко тежи космическата станция Скайлаб според американските твърдения?",
     "77 тона.",
     "Според американските твърдения, тя тежи 77 тона"),
    (12, "Колко обиколки на Земята прави Герман Титов с „Восток 2“ и колко време продължава полетът?",
     "Повече от 17 обиколки за 1 денонощие, 1 час и 18 минути.",
     "за 1 денонощие 1 час и 18 минути прави повече от 17 обиколки на Земята"),
    (13, "На коя дата е регионалният полуфинал на Red Bull Kart Fight във Варна и на коя писта?",
     "На 26.04.2026 г. на Картинг писта Виница.",
     "Варна – 26.04.2026 – Картинг писта Виница"),
    (13, "Колко точки получава пилотът на 7-о място в полуфинал на Red Bull Kart Fight?",
     "14 точки.",
     "2 25 7 14"),
]


def squash(text: str) -> str:
    return " ".join(text.split())


def source_text(path: Path) -> str:
    if path.suffix == ".pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    return "\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())


def to_pdf(path: Path, folder: Path) -> Path:
    if path.suffix == ".pdf":
        return path
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(folder), str(path)],
                   check=True, capture_output=True)
    return folder / f"{path.stem}.pdf"


def render(path: Path, dpi: int) -> list[Image.Image]:
    pdf = pdfium.PdfDocument(str(path))
    try:
        return [page.render(scale=dpi / 72).to_pil().convert("L") for page in pdf]
    finally:
        pdf.close()


def turn(page: Image.Image, degrees: float) -> Image.Image:
    return page.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)


def add_noise(page: Image.Image, sigma: float, rng, specks: float = 0.0) -> Image.Image:
    a = np.asarray(page, dtype=np.float32) + rng.normal(0, sigma, (page.height, page.width))
    if specks:
        a[rng.random(a.shape) < specks] = 0
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def photograph(page: Image.Image, rng) -> Image.Image:
    """A page photographed by hand: seen at an angle, unevenly lit, slightly out of focus."""
    w, h = page.size
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    seen = [(0.05 * w, 0.03 * h), (0.96 * w, 0.0), (w, 0.98 * h), (0.0, h)]
    # PIL wants the map from the output back to the input
    rows, values = [], []
    for (x, y), (u, v) in zip(seen, corners):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    coefficients = np.linalg.solve(np.array(rows), np.array(values))
    page = page.transform((w, h), Image.Transform.PERSPECTIVE, tuple(coefficients),
                          Image.Resampling.BICUBIC, fillcolor=90)
    page = page.filter(ImageFilter.GaussianBlur(0.8))
    light = np.linspace(1.0, 0.55, w)[None, :] * np.linspace(1.0, 0.85, h)[:, None]
    lit = np.asarray(page, dtype=np.float32) * light
    return add_noise(Image.fromarray(lit.astype(np.uint8)), 6, rng)


def degrade(name: str, page: Image.Image, rng) -> Image.Image:
    if "skew-2deg" in name:
        return turn(page, 2)
    if "skew-7deg" in name:
        return turn(page, -7)
    if "skew-1deg" in name:
        return turn(page, 1)
    if "rotated-90" in name:
        return page.transpose(Image.Transpose.ROTATE_90)
    if "rotated-180" in name:
        return page.transpose(Image.Transpose.ROTATE_180)
    if "noise" in name:
        return add_noise(page, 35, rng, specks=0.01)
    if "faded" in name:
        return add_noise(page.point(lambda v: 170 + v * 60 // 255), 5, rng)
    if "fax" in name:
        return add_noise(page, 45, rng).point(lambda v: 255 if v > 128 else 0).convert("1")
    if "phone" in name:
        return photograph(page, rng)
    return page


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "text").mkdir(parents=True, exist_ok=True)
    texts, manifest = {}, []

    with tempfile.TemporaryDirectory() as tmp:
        for number, (name, source, dpi, quality) in enumerate(SCANS, start=1):
            rng = np.random.default_rng(number)
            path = SOURCE_DIR / source
            texts[number] = source_text(path)
            pages = [degrade(name, p, rng) for p in render(to_pdf(path, Path(tmp)), dpi)]
            options = {"quality": quality} if quality else {}
            target = PDF_DIR / f"{name}.pdf"
            pages[0].save(target, save_all=True, append_images=pages[1:], resolution=dpi, **options)

            with pdfplumber.open(target) as pdf:
                if any(page.chars for page in pdf.pages):
                    raise SystemExit(f"{target} has a text layer")
            (DATASET_DIR / "text" / f"{name}.txt").write_text(texts[number], encoding="utf-8")
            manifest.append({"file": target.name, "source": source, "dpi": dpi, "pages": len(pages)})
            print(f"{target.name}: {len(pages)} pages, {target.stat().st_size // 1024} KB, from {source}")

    with open(DATASET_DIR / "questions.jsonl", "w", encoding="utf-8") as f:
        for i, (number, question, answer, evidence) in enumerate(QUESTIONS, start=1):
            if squash(evidence) not in squash(texts[number]):
                raise SystemExit(f"Question {i}: the passage is not in the source: {evidence}")
            file = f"{SCANS[number - 1][0]}.pdf"
            f.write(json.dumps({
                "question_id": f"scan-{i:02d}", "question": question, "answer": answer,
                "gold_file": file, "gold_files": [file], "category": SCANS[number - 1][0][8:],
                "synthesizer": "hand_written", "reference_contexts": [evidence],
            }, ensure_ascii=False) + "\n")
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(QUESTIONS)} questions, {len(SCANS)} scans")


if __name__ == "__main__":
    main()

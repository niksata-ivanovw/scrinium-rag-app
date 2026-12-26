"""
parsers/ocr_text.py - the text of a scanned page (from ocr.py) -> blocks.

The model returns plain text or light Markdown: tables as "| a | b |", sometimes "# heading" or "**heading**".
There are no font sizes, so a plain heading is recognised by its shape: a short line without a final
punctuation mark, followed by a long one.
"""
import re

from .common import BULLET, TERMINAL, Block, clean, table_to_blocks

_SEPARATOR = re.compile(r"\|?[\s:|-]*-[\s:|-]*\|?")  # the |---|---| line under a table's header
_MD_HEADING = re.compile(r"#{1,6}\s+(.+)")
_BOLD_LINE = re.compile(r"(?:\*\*|__)([^*]{1,120}?)(?:\*\*|__)")
_PAGE_NUMBER = re.compile(r"\W*\d+\W*")

HEADING_MAX = 80  # characters
WRAPPED_MIN = 60  # characters; a line at least this long that doesn't end a sentence goes on in the next one


def _table(lines: list[str]) -> list[Block]:
    rows, has_header = [], False
    for i, line in enumerate(lines):
        if _SEPARATOR.fullmatch(line):
            has_header = has_header or i == 1
            continue
        cells = re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))
        rows.append([clean(re.sub(r"<br\s*/?>|\*\*", " ", c).replace("\\|", "|")) for c in cells])
    return table_to_blocks(rows, has_header)


def _looks_like_heading(line: str, following: str) -> bool:
    if len(line) > HEADING_MAX or line.endswith(TERMINAL + (",", "-")) or line[:1] in "-–—•▪*|":
        return False
    first = next((c for c in line if c.isalpha()), "")
    return first.isupper() and len(following) > HEADING_MAX and not following.startswith("|")


def text_to_blocks(text: str) -> list[Block]:
    lines = [l.strip() for l in text.splitlines() if not l.strip().startswith("```")]
    while lines and (not lines[0] or _PAGE_NUMBER.fullmatch(lines[0])):
        lines.pop(0)
    while lines and (not lines[-1] or _PAGE_NUMBER.fullmatch(lines[-1])):
        lines.pop()

    blocks: list[Block] = []
    paragraph, table = "", []
    fresh = True  # a heading can only start after a blank line, a finished sentence or another heading

    def flush():
        nonlocal paragraph, table
        if table:
            blocks.extend(_table(table))
        if re.search(r"\w", paragraph):
            blocks.append(("para", clean(paragraph), ""))
        paragraph, table = "", []

    for i, line in enumerate(lines):
        if not line:
            flush()
            fresh = True
            continue
        if line.startswith("|"):
            if paragraph:
                flush()
            table.append(line)
            continue
        if table:
            flush()
            fresh = True
        following = next((l for l in lines[i + 1:] if l), "")
        marked = _MD_HEADING.fullmatch(line) or _BOLD_LINE.fullmatch(line)
        plain = line.replace("**", "")
        if marked or (fresh and _looks_like_heading(plain, following)):
            flush()
            heading = clean((marked.group(1) if marked else plain).replace("**", ""))
            if heading:
                blocks.append(("para", heading, "Heading"))
            fresh = True
            continue
        goes_on = paragraph and not paragraph.endswith(TERMINAL) and not BULLET.match(plain)
        if goes_on and re.search(r"[^\W\d_]-$", paragraph) and plain[:1].islower():
            paragraph = paragraph[:-1] + plain  # a word split across lines
        elif goes_on and (plain[:1].islower() or len(lines[i - 1]) >= WRAPPED_MIN):
            paragraph += " " + plain
        else:
            flush()
            paragraph = plain
        fresh = plain.endswith(TERMINAL)
    flush()
    return blocks

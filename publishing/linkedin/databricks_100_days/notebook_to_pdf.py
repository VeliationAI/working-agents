"""Convert the challenge notebooks into clean, readable PDFs.

    python publishing/linkedin/databricks_100_days/notebook_to_pdf.py
"""

from __future__ import annotations

import html
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import nbformat
from fpdf import FPDF

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "pdf"

PAGE_W, PAGE_H = 595.28, 841.89  # A4
LEFT, RIGHT = 48, 48
TOP, BOTTOM = 76, 52
CONTENT_W = PAGE_W - LEFT - RIGHT

NAVY = (16, 28, 48)
INK = (34, 36, 40)
MUTED = (100, 106, 116)
GOLD = (168, 124, 52)
CODE_BG = (244, 246, 248)
OUT_BG = (240, 247, 244)
LINE = (214, 218, 224)
HEAD_BG = (16, 28, 48)


class TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.row is not None and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if any(value for value in self.row):
                self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def parse_table(markup: str) -> list[list[str]]:
    parser = TableParser()
    parser.feed(markup)
    width = max((len(row) for row in parser.rows), default=0)
    return [row + [""] * (width - len(row)) for row in parser.rows]


def clean_inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return html.unescape(text)


class NotebookPDF(FPDF):
    def __init__(self, footer: str) -> None:
        super().__init__(unit="pt", format="A4")
        self.footer_text = footer
        self.set_auto_page_break(True, margin=BOTTOM)
        self.set_margins(LEFT, TOP, RIGHT)
        windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for family, style, filename in (
            ("Georgia", "", "georgia.ttf"),
            ("Georgia", "B", "georgiab.ttf"),
            ("Calibri", "", "calibri.ttf"),
            ("Calibri", "B", "calibrib.ttf"),
            ("Consolas", "", "consola.ttf"),
        ):
            self.add_font(family, style, str(windir / filename))

    def header(self) -> None:
        self.set_fill_color(*NAVY)
        self.rect(0, 0, PAGE_W, 28, style="F")
        self.set_fill_color(*GOLD)
        self.rect(0, 28, PAGE_W, 3, style="F")
        self.set_xy(LEFT, 8)
        self.set_font("Calibri", "B", 10)
        self.set_text_color(255, 255, 255)
        self.cell(CONTENT_W, 14, "100 Days of Data Engineering with Databricks")
        # The header moves the cursor. Put it back below the header bar.
        self.set_xy(LEFT, TOP)

    def footer(self) -> None:
        self.set_y(-36)
        self.set_font("Calibri", "", 9)
        self.set_text_color(*MUTED)
        self.cell(CONTENT_W * 0.75, 12, self.footer_text)
        self.cell(CONTENT_W * 0.25, 12, f"Page {self.page_no()}", align="R")

    def ensure(self, height: float) -> None:
        if self.get_y() + height > PAGE_H - BOTTOM:
            self.add_page()

    def paragraph(self, text: str, size: float = 11.5, style: str = "", color=INK, indent: float = 0, after: float = 6) -> None:
        self.set_font("Calibri", style, size)
        self.set_text_color(*color)
        self.set_x(LEFT + indent)
        self.multi_cell(CONTENT_W - indent, size * 1.38, clean_inline(text), align="L")
        self.ln(after)

    def heading(self, text: str, level: int) -> None:
        sizes = {1: 24, 2: 16, 3: 13}
        size = sizes.get(level, 12)
        self.ln(8 if level > 1 else 4)
        self.ensure(size * 2.4)
        self.set_font("Georgia", "B", size)
        self.set_text_color(*NAVY)
        self.set_x(LEFT)
        self.multi_cell(CONTENT_W, size * 1.25, clean_inline(text), align="L")
        if level == 2:
            y = self.get_y() + 2
            self.set_draw_color(*GOLD)
            self.set_line_width(1.2)
            self.line(LEFT, y, LEFT + 42, y)
            self.ln(8)
        else:
            self.ln(5)

    def code_block(self, text: str, label: str, background) -> None:
        lines: list[str] = []
        self.set_font("Consolas", "", 9.5)
        for raw in text.rstrip("\n").splitlines() or [""]:
            raw = raw.replace("\t", "    ")
            if self.get_string_width(raw) <= CONTENT_W - 20:
                lines.append(raw)
                continue
            current = ""
            for char in raw:
                if self.get_string_width(current + char) > CONTENT_W - 20:
                    lines.append(current)
                    current = "  " + char
                else:
                    current += char
            lines.append(current)

        line_h = 13
        label_h = 18
        index = 0
        first = True
        while index < len(lines):
            available = PAGE_H - BOTTOM - self.get_y()
            capacity = int((available - (label_h if first else 8) - 10) // line_h)
            if capacity < 3:
                self.add_page()
                continue
            chunk = lines[index:index + capacity]
            block_h = len(chunk) * line_h + 12 + (label_h if first else 0)
            y = self.get_y()
            self.set_fill_color(*background)
            self.set_draw_color(*LINE)
            self.rect(LEFT, y, CONTENT_W, block_h, style="DF")
            text_y = y + 6
            if first:
                self.set_xy(LEFT + 10, y + 4)
                self.set_font("Calibri", "B", 8.5)
                self.set_text_color(*GOLD if label == "CODE" else (22, 112, 92))
                self.cell(CONTENT_W - 20, 12, label)
                text_y = y + label_h
            self.set_font("Consolas", "", 9.5)
            self.set_text_color(*INK)
            for offset, line in enumerate(chunk):
                self.set_xy(LEFT + 10, text_y + offset * line_h)
                self.cell(CONTENT_W - 20, line_h, line)
            self.set_y(y + block_h + 8)
            index += len(chunk)
            first = False

    def table(self, rows: list[list[str]]) -> None:
        if not rows:
            return
        columns = len(rows[0])
        # Drop a blank index header only when the body uses a numeric index.
        widths = []
        self.set_font("Calibri", "", 10.5)
        for col in range(columns):
            longest = max(self.get_string_width(str(row[col])) for row in rows)
            widths.append(longest + 16)
        total = sum(widths)
        if total > CONTENT_W:
            scale = CONTENT_W / total
            widths = [w * scale for w in widths]
        elif total < CONTENT_W:
            extra = (CONTENT_W - total) / columns
            widths = [w + min(extra, 30) for w in widths]

        row_h = 20
        table_h = row_h * len(rows)
        if table_h < PAGE_H - TOP - BOTTOM and self.get_y() + table_h > PAGE_H - BOTTOM:
            self.add_page()
        for r, row in enumerate(rows):
            if self.get_y() + row_h > PAGE_H - BOTTOM:
                self.add_page()
                self.draw_row(rows[0], widths, row_h, header=True)
            self.draw_row(row, widths, row_h, header=(r == 0), shaded=(r % 2 == 0 and r != 0))
        self.ln(10)

    def draw_row(self, row, widths, row_h, header=False, shaded=False) -> None:
        x = LEFT
        y = self.get_y()
        for value, width in zip(row, widths):
            if header:
                self.set_fill_color(*HEAD_BG)
                self.set_text_color(255, 255, 255)
                self.set_font("Calibri", "B", 10.5)
            else:
                self.set_fill_color(*( (245, 243, 238) if shaded else (255, 255, 255) ))
                self.set_text_color(*INK)
                self.set_font("Calibri", "", 10.5)
            self.set_draw_color(*LINE)
            self.rect(x, y, width, row_h, style="DF")
            self.set_xy(x + 6, y + 3)
            self.cell(width - 12, row_h - 6, str(value))
            x += width
        self.set_y(y + row_h)


def render_markdown(pdf: NotebookPDF, source: str) -> None:
    lines = source.splitlines()
    i = 0
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            pdf.paragraph(" ".join(part.strip() for part in paragraph))
            paragraph.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            language = stripped[3:].strip()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            label = "DATABRICKS CODE" if language == "python" else "CODE"
            pdf.code_block("\n".join(block), label, CODE_BG)
        elif re.match(r"^#{1,6}\s+\S", stripped):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            following = 190 if level > 1 else 40
            if pdf.get_y() + following > PAGE_H - BOTTOM:
                pdf.add_page()
            pdf.heading(stripped[level:].strip(), level)
        elif re.match(r"^([-*]|\d+\.)\s+", stripped):
            flush()
            item = re.sub(r"^([-*]|\d+\.)\s+", "", stripped)
            marker = "•" if stripped[0] in "-*" else stripped.split(".", 1)[0] + "."
            pdf.set_font("Calibri", "", 11.5)
            pdf.set_text_color(*INK)
            pdf.set_xy(LEFT + 8, pdf.get_y())
            pdf.cell(16, 16, marker)
            pdf.set_xy(LEFT + 24, pdf.get_y())
            pdf.multi_cell(CONTENT_W - 24, 16, clean_inline(item), align="L")
            pdf.ln(2)
        elif stripped.startswith("#") and not stripped.startswith("# "):
            flush()
            pdf.paragraph(stripped, size=11, style="B", color=NAVY)
        elif not stripped:
            flush()
        else:
            paragraph.append(stripped)
        i += 1
    flush()


def output_text(output) -> tuple[str, str | None]:
    kind = output.get("output_type")
    if kind == "stream":
        return "".join(output.get("text", "")), None
    if kind in {"execute_result", "display_data"}:
        data = output.get("data", {})
        table = data.get("text/html")
        plain = "".join(data.get("text/plain", ""))
        return plain, "".join(table) if table else None
    if kind == "error":
        return f"{output.get('ename')}: {output.get('evalue')}", None
    return "", None


def convert(path: Path) -> Path:
    nb = nbformat.read(path, as_version=4)
    title = path.stem.replace("_", " ")
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            first = next((line for line in cell.source.splitlines() if line.startswith("# ")), None)
            if first:
                title = first[2:].strip()
                break

    pdf = NotebookPDF(title)
    pdf.set_title(title)
    pdf.add_page()

    for cell in nb.cells:
        if cell.cell_type == "markdown":
            render_markdown(pdf, cell.source)
        elif cell.cell_type == "code":
            pdf.ln(2)
            pdf.code_block(cell.source, "CODE", CODE_BG)
            for output in cell.get("outputs", []):
                plain, markup = output_text(output)
                if markup and "<table" in markup:
                    rows = parse_table(markup)
                    pdf.set_font("Calibri", "B", 8.5)
                    pdf.set_text_color(22, 112, 92)
                    pdf.set_x(LEFT)
                    pdf.cell(CONTENT_W, 12, "OUTPUT")
                    pdf.ln(14)
                    pdf.table(rows)
                elif plain.strip():
                    pdf.code_block(plain, "OUTPUT", OUT_BG)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUT_DIR / f"{path.stem}.pdf"
    pdf.output(str(destination))
    return destination


def main() -> None:
    notebooks = sorted(HERE.glob("day_*.ipynb"))
    if not notebooks:
        raise SystemExit("No day_*.ipynb notebooks found.")
    for notebook in notebooks:
        print(convert(notebook))


if __name__ == "__main__":
    main()

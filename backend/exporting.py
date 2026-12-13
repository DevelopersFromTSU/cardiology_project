"""Экспорт черновиков в .docx и .txt: заголовок, дата, тезисы, под каждым — цитаты (документ, страница)."""
import io
from datetime import datetime

VERDICT = {"correct": "верно", "error": "ошибка"}


def _cite_line(c: dict) -> str:
    clause = f", п. {c['clause']}" if c.get("clause") else ""
    return f"{c['documentTitle']}, стр. {c['page']}{clause}"


def _report_lines(title: str, statements: list[dict]) -> list[tuple[str, str]]:
    """[(style, text)] — общий список для txt и docx"""
    out = [("h1", f"Черновик протокола осмотра — {title}"), ("date", f"Дата: {datetime.now():%d.%m.%Y}")]
    if not statements:
        out.append(("p", "Черновик отсутствует."))
    section = None
    for i, s in enumerate(statements, start=1):
        if s.get("section") and s["section"] != section:
            section = s["section"]
            out.append(("h2", section))
        out.append(("st", f"{i}. {s['text']}"))
        fb = s.get("feedback")
        if fb:
            tags = f" ({', '.join(fb['tags'])})" if fb.get("tags") else ""
            out.append(("meta", f"Разметка: {VERDICT.get(fb['verdict'], fb['verdict'])}{tags}"))
            if fb.get("comment"):
                out.append(("meta", f"Комментарий: {fb['comment']}"))
        if not s.get("citations"):
            out.append(("meta", "Цитаты: нет"))
        for c in s.get("citations") or []:
            out.append(("cite", _cite_line(c)))
            out.append(("quote", f"«{c.get('quote', '')}»"))
    return out


def build_txt(reports: list[tuple[str, list[dict]]]) -> bytes:
    blocks = []
    for title, statements in reports:
        lines = []
        for style, text in _report_lines(title, statements):
            if style == "h2":
                lines.append(f"\n{text.upper()}")
            elif style in ("meta", "cite"):
                lines.append(f"   {'— ' if style == 'cite' else ''}{text}")
            elif style == "quote":
                lines.append(f"     {text}")
            else:
                lines.append(text)
        blocks.append("\n".join(lines))
    return ("﻿" + ("\n\n" + "=" * 60 + "\n\n").join(blocks)).encode("utf-8")


def build_docx(reports: list[tuple[str, list[dict]]]) -> bytes:
    from docx import Document
    from docx.shared import Pt, Cm

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    for ri, (title, statements) in enumerate(reports):
        if ri > 0:
            doc.add_page_break()
        for kind, text in _report_lines(title, statements):
            if kind == "h1":
                doc.add_heading(text, level=1)
            elif kind == "h2":
                doc.add_heading(text, level=2)
            elif kind == "date":
                doc.add_paragraph().add_run(text).italic = True
            elif kind == "st":
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(8)
                num, _, rest = text.partition(" ")
                p.add_run(num + " ").bold = True
                p.add_run(rest)
            elif kind == "cite":
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.6)
                p.add_run(text).bold = True
            elif kind == "quote":
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(1.2)
                p.add_run(text).italic = True
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.6)
                p.add_run(text).italic = True
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

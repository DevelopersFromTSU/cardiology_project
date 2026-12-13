"""Извлечение текста из анкет: .txt, .md, .docx, .pdf (с текстовым слоем)."""
from pathlib import Path


class ParseError(Exception):
    pass


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1251", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ParseError("Не удалось определить кодировку текстового файла.")


def _read_docx(path: Path) -> str:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = docx.Document(str(path))
    except Exception as e:  # повреждён / не docx / защищён паролем
        raise ParseError("Не удалось открыть .docx: файл повреждён или защищён паролем.") from e

    # обходим тело документа по порядку, чтобы ответы оставались под своими заголовками
    parts: list[str] = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(el, doc).text.strip()
            if text:
                parts.append(text)
        elif tag == "tbl":
            # анкеты часто сделаны таблицей «вопрос | ответ»
            for row in Table(el, doc).rows:
                cells = [c.text.strip() for c in row.cells]
                uniq = [c for i, c in enumerate(cells) if c and c not in cells[:i]]
                if uniq:
                    parts.append(" | ".join(uniq))
    return "\n".join(parts)


def _read_pdf(path: Path) -> str:
    import fitz  # PyMuPDF

    try:
        with fitz.open(str(path)) as pdf:
            if pdf.needs_pass:
                raise ParseError("PDF защищён паролем.")
            return "\n".join(page.get_text("text") for page in pdf)
    except ParseError:
        raise
    except Exception as e:
        raise ParseError("Не удалось открыть PDF: файл повреждён или это не PDF.") from e


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        text = _read_text(path)
    elif ext == ".docx":
        text = _read_docx(path)
    elif ext == ".pdf":
        text = _read_pdf(path)
    else:
        raise ParseError(f"Неподдерживаемый формат: {ext}")
    text = text.strip()
    if len(text) < 20:
        raise ParseError(
            "В файле почти нет текста. Если это скан, нужен PDF с текстовым слоем или .docx."
        )
    return text

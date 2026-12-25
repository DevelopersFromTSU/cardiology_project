"""Вся книга одной командой: оглавление -> лишние страницы -> таблицы и стыки -> картинки и схемы (Qwen) -> дерево -> чанки.

Запуск из корня проекта (python с pymupdf, torch, peft, openai; см. docs/PIPELINE.md):
    python scripts/pipeline/build_book.py "книга.pdf" [--joints local|gemini|rule] [--vision qwen|none|...] [--only assemble]
Этапы:
    1. sections.skip_pages   страницы начала книги и списка литературы пропускаются
    2. run_book.run          таблицы (сетка, названия, сноски, склейка через страницы моделью Qwen3-4B LoRA)
                             картинки и схемы (детектор v7 -> чтение блоков и сборка описания моделью Qwen в облаке)
    3. assemble_book         разделы по оглавлению + метки таблиц/картинок в тексте -> final/{tree,parents,children,objects}
Результат: work/pipeline/<книга>/final/ (sections.jsonl, chunks.jsonl, objects.jsonl).
Повторный запуск дёшев: сетки таблиц и ответы Qwen по картинкам берутся из кэша (grid.json, vision_cache.json).
--only assemble пересобирает только итог (без таблиц и картинок) из уже готовых промежуточных файлов."""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--joints", default="rule", choices=["local", "gemini", "gemini_full", "rule"], help="кто решает стыки таблиц между страницами (rule — без модели, локально)")
    ap.add_argument("--vision", default="auto", help="auto (модель роли vision из work/kb/settings.json) | cv (локально на CPU: OCR + OpenCV, тип картинки — qwen3.5:4b в Ollama) | qwen (облако DashScope) | none (только вырезать картинки) | ollama:<модель> | gemini | local")
    ap.add_argument("--adapter", default=str(ROOT / "models/joints_lora_v7_real"))
    ap.add_argument("--chunker", default="rules", choices=["gemini", "rules"], help="кто делит текст раздела на чанки (границы); gemini при сбое откатывается на правила")
    ap.add_argument("--only", choices=["assemble"], help="пересобрать только дерево и чанки")
    ap.add_argument("--out", help="папка книги (по умолчанию work/pipeline/<имя PDF>)")
    a = ap.parse_args()
    pdf = Path(a.pdf)
    if not pdf.exists():
        sys.exit(f"нет файла: {pdf}")
    if a.vision == "auto":
        from llm import settings
        a.vision = settings()["vision"]
    if a.only != "assemble":
        if a.vision == "qwen":
            from qwen_cloud import have_key
            if not have_key():
                sys.exit("не задан DASHSCOPE_API_KEY: добавьте его в переменные среды или в файл .env.qwen (см. scripts/pipeline/qwen_cloud.py). "
                         "Без картинок можно запустить с --vision none.")
        import run_book
        run_book.run(str(pdf), a.joints, a.adapter, a.vision, out=a.out)
    import assemble_book
    fin = assemble_book.assemble(pdf, out=a.out, chunker=a.chunker)
    if a.vision == "qwen":
        from qwen_cloud import USAGE
        print(f"Qwen за этот запуск: запросов {USAGE['calls']}, токенов на входе {USAGE['in']}, на выходе {USAGE['out']}")
    print(f"\nготово: {fin}")


if __name__ == "__main__":
    main()

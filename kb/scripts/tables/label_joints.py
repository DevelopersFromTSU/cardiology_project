"""Предразметка настоящих стыков сильной моделью (OpenRouter): split или new_row и колонки.

Запуск: python scripts/tables/label_joints.py [--model ИМЯ] [--force]
Берёт work/joints_data/*.json, для каждого real с kind=joint без ответа спрашивает модель
и пишет в поле label / cols / llm_raw. Поле rule (правила кода) не трогает: потом сравниваем.
Ответы кэшируются в самих файлах; повторный запуск спрашивает только то, чего нет.
"""
import argparse, json, re, sys
from pathlib import Path
from restore_llm import MODELS, call_openrouter, parse

ROOT = Path(__file__).resolve().parents[2]

PROMPT = """Таблица из клинических рекомендаций разорвана границей страницы. Ячейки строк перечислены с номером колонки; (пусто) — пустая ячейка.

Страница А, последние строки таблицы:
{tail}

Страница Б, первая строка:
{first}

Определи, разрезала ли граница страницы ячейку посередине: текст ячейки на странице А обрывается (на полуслове, запятой, союзе, без конца фразы), а на странице Б продолжается тот же текст.
Если все ячейки страницы А закончены, а строка Б начинает собственное содержание (в том числе пустые ячейки под объединённой по вертикали ячейкой), это новая строка.
Правило: split, если текст на странице Б начинается с маркера пункта («-», «•», «–») или продолжает фразу, оборванную на странице А (в том числе список внутри ячейки при пустой первой колонке). new_row, если в ячейке начинается самостоятельное значение (дозировка, класс, название), даже когда первая колонка пуста из-за объединения.

Ответь только JSON: {{"answer": "split" или "new_row", "cols": [номера колонок страницы Б, чей текст дописывает ячейку страницы А; для new_row пусто]}}"""


def show(row):
    return " | ".join(f"[кол.{c['col'] + 1}] {re.sub(r'\\s+', ' ', c['text']).strip() or '(пусто)'}" for c in row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODELS["openrouter"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for f in sorted((ROOT / "work" / "joints_data").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        todo = [r for r in d["real"] if r["kind"] == "joint" and (a.force or r.get("llm_raw") is None)]
        for n, r in enumerate(todo, 1):
            prompt = PROMPT.format(tail="\n".join(show(x) for x in r["tail"]), first=show(r["first"]))
            raw = call_openrouter(a.model, prompt, [])
            ans = parse(raw) or {}
            r["llm_raw"] = raw
            r["label"] = ans.get("answer") if ans.get("answer") in ("split", "new_row") else None
            r["cols"] = [int(x) - 1 for x in ans.get("cols", []) if str(x).isdigit()] if r["label"] == "split" else []
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{f.stem[:30]} {r['pages']} {n}/{len(todo)}: модель {r['label']}, правила {r['rule']}", flush=True)


if __name__ == "__main__":
    main()

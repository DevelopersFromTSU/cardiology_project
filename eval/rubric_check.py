"""Проверка черновика записи кардиолога по чек-листу из замечаний врача-эксперта.

Без LLM-судьи: каждый пункт — регулярное выражение «должно быть» или «не должно быть».
Это грубая проверка на наличие главного (ИМТ, исключение ОКС, срочность, обследование,
вопросы врачу, статус документа). Что формулировка клинически точна, она не доказывает.

  python -m eval.rubric_check Анкеты/etalon/rubric_11.json черновик.md
  python -m eval.rubric_check Анкеты/etalon/rubric_11.json черновик.docx --json
Вход: .md, .txt или .docx. Код возврата 1, если есть непройденные пункты.
"""
import argparse, json, re, sys
from pathlib import Path


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        import docx
        d = docx.Document(str(path))
        return "\n".join(p.text for p in d.paragraphs)
    return path.read_text(encoding="utf-8")


def norm(s: str) -> str:
    return s.lower().replace("ё", "е").replace(" ", " ")


def run_check(c: dict, text: str):
    flags = re.I | re.S
    hits = [p for p in c.get("any", []) if re.search(norm(p), text, flags)]
    miss_all = [p for p in c.get("all", []) if not re.search(norm(p), text, flags)]
    if c["type"] == "require":
        ok = (not c.get("any") or bool(hits)) and not miss_all
        why = "" if ok else ("нет ни одного из: " + " | ".join(c.get("any", [])) if c.get("any") and not hits
                              else "нет: " + " | ".join(miss_all))
    else:  # forbid
        found = [p for p in c.get("any", []) if re.search(norm(p), text, flags)]
        ok = not found
        why = "" if ok else "найдено: " + " | ".join(found)
    return ok, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rubric")
    ap.add_argument("draft")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rub = json.loads(Path(a.rubric).read_text(encoding="utf-8"))
    text = norm(read_text(Path(a.draft)))
    # заголовки разделов ищем по строкам, поэтому переводы строк сохраняем; для остальных пунктов тоже
    res = []
    for c in rub["checks"]:
        ok, why = run_check(c, text)
        res.append({"id": c["id"], "group": c.get("group", ""), "desc": c["desc"], "ok": ok, "why": why})
    passed = sum(r["ok"] for r in res)
    if a.json:
        print(json.dumps({"rubric": rub["id"], "passed": passed, "total": len(res), "checks": res},
                         ensure_ascii=False, indent=2))
    else:
        print(f'{rub["id"]}: {passed}/{len(res)} пунктов')
        group = None
        for r in res:
            if r["group"] != group:
                group = r["group"]; print(f"\n[{group}]")
            print(f'  {"✓" if r["ok"] else "✗"} {r["desc"]}' + ("" if r["ok"] else f'\n      ({r["why"]})'))
    sys.exit(0 if passed == len(res) else 1)


if __name__ == "__main__":
    main()

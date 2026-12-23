"""Привязка ячеек стыка по положению (x), а не по номеру колонки.

Для каждой ячейки первой строки страницы Б код находит ячейку над ней на странице А (в ближайшей строке выше,
где есть перекрытие по горизонтали), считает ширину ячейки в % от ширины таблицы и помечает случаи:
    ok     — над ячейкой ровно одна ячейка страницы А;
    wide   — Б перекрывает несколько ячеек А (Б шире: объединение, колонки А разбиты мельче);
    none   — над ячейкой на А ничего нет (колонки нет на странице А).
Запуск: python scripts/tables/joint_pairs.py   (только стандартная библиотека) — статистика по work/joints_data/*.json
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN_OVERLAP = 3.0       # pt: меньше — считаем, что колонки не пересекаются


def overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0])


def pair_cells(tail, first):
    """tail: последние строки страницы А, first: первая строка страницы Б (ячейки с bbox и text).
    -> список пар по ячейкам первой строки Б, слева направо."""
    cells = [c for row in tail for c in row] + list(first)
    x0, x1 = min(c["bbox"][0] for c in cells), max(c["bbox"][2] for c in cells)
    pairs = []
    for c in sorted(first, key=lambda c: c["bbox"][0]):
        found = []
        for row in reversed(tail):                      # ближайшая строка выше, где есть перекрытие
            found = [t for t in row if overlap(t["bbox"], c["bbox"]) > MIN_OVERLAP]
            if found:
                break
        found.sort(key=lambda t: t["bbox"][0])
        pairs.append({"b": c, "a": found, "width_pct": round(100 * (c["bbox"][2] - c["bbox"][0]) / (x1 - x0)),
                      "status": "none" if not found else "ok" if len(found) == 1 else "wide"})
    return pairs


def main():
    stat = {"ok": 0, "wide": 0, "none": 0}
    stat_text = {"ok": 0, "wide": 0, "none": 0}
    joints, needs = 0, []
    for f in sorted((ROOT / "work" / "joints_data").glob("*.json")):
        if f.name == "disputed.json":
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        for r in d["real"]:
            if r["kind"] != "joint":
                continue
            joints += 1
            pairs = pair_cells(r["tail"], r["first"])
            for p in pairs:
                stat[p["status"]] += 1
                if p["b"]["text"].strip():
                    stat_text[p["status"]] += 1
            bad = [p for p in pairs if p["b"]["text"].strip() and p["status"] != "ok"]
            if bad:
                needs.append((d["book"][:24], r["pages"], r["label"], [(p["status"], p["width_pct"]) for p in bad]))
    print(f"стыков {joints}; ячеек первой строки Б: {sum(stat.values())}, из них с текстом {sum(stat_text.values())}")
    print("все ячейки    :", stat)
    print("ячейки с текстом:", stat_text)
    print(f"стыков, где каждая ячейка с текстом привязана однозначно: {joints - len(needs)} из {joints} ({100 * (joints - len(needs)) // joints}%)")
    for n in needs:
        print("  требует разбора:", n)


if __name__ == "__main__":
    main()

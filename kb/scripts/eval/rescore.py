"""Пересчёт сохранённых ответов work/reading/*.json без запуска моделей: python scripts/eval/rescore.py eslav paddlevl [-v]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_read import GOLD, OUT, line, score
G = json.loads(GOLD.read_text(encoding="utf-8"))
for n in [a for a in sys.argv[1:] if a != "-v"]:
    S = score(G, [r["pred"] for r in json.loads((OUT / f"{n}.json").read_text(encoding="utf-8"))]); print(line(n, S, 0))
    for r in S if "-v" in sys.argv else []:
        if not r["ok"]:
            print("  ", r["n"], r["err"], "ЧИСЛА" if r["num"] is False else "", "|", r["pred"].replace("\n", "⏎")[:100], "|", r["gold"].replace("\n", "⏎")[:100])

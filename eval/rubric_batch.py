"""Проверка черновиков прогона по эталонным чек-листам — все анкеты прогона одной командой.

    python -m eval.rubric_batch nemotron-v2
    python -m eval.rubric_batch nemotron-v2 nemotron-v3      # сравнить прогоны

Для каждой анкеты прогона eval/runs/<прогон>/<анкета>.json берётся чек-лист
Анкеты/etalon/rubric_<номер>.json (anketa_03_lay → rubric_03.json, anketa_04_bez_smp → rubric_04.json).
Пункты с условием по анкете (if_anketa/unless_anketa) проверяются по тексту самой анкеты из Анкеты/.
Черновик собирается так же, как выгрузка .txt из стенда, и сохраняется рядом: <анкета>.draft.txt.
Итог — таблица баллов и список непройденных пунктов; сводка пишется в eval/runs/<прогон>/rubric.md.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import exporting  # noqa: E402
from eval.rubric_check import applies, norm, run_check  # noqa: E402

RUNS = ROOT / "eval" / "runs"
RUBRICS = ROOT / "Анкеты" / "etalon"
ANKETY = ROOT / "Анкеты"


def rubric_for(stem: str) -> Path | None:
    m = re.match(r"anketa_(\d+)", stem)
    if not m:
        return None
    p = RUBRICS / f"rubric_{m.group(1)}.json"
    return p if p.exists() else None


def check_run(label: str) -> dict[str, dict]:
    out = {}
    for f in sorted((RUNS / label).glob("anketa_*.json")):
        rub_path = rubric_for(f.stem)
        if not rub_path:
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        text = exporting.build_txt([(f.stem, data.get("statements") or [])]).decode("utf-8")
        (RUNS / label / f"{f.stem}.draft.txt").write_text(text, encoding="utf-8")
        rub = json.loads(rub_path.read_text(encoding="utf-8"))
        q = (data.get("meta") or {}).get("questionnaire") or f"{f.stem}.txt"
        anketa = (ANKETY / q).read_text(encoding="utf-8-sig") if (ANKETY / q).exists() else None
        t = norm(text)
        res = []
        for c in rub["checks"]:
            if not applies(c, anketa):
                continue
            ok, why = run_check(c, t)
            res.append({"id": c["id"], "desc": c["desc"], "ok": ok, "why": why})
        out[f.stem] = {"passed": sum(r["ok"] for r in res), "total": len(res), "checks": res,
                       "statements": len(data.get("statements") or []),
                       "warning": data.get("warning"), "seconds": round((data.get("timing") or {}).get("totalMs", 0) / 1000)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+", help="имена прогонов в eval/runs/")
    a = ap.parse_args()
    results = {lb: check_run(lb) for lb in a.labels}
    stems = sorted({s for r in results.values() for s in r})
    if not stems:
        sys.exit("Нет анкет с чек-листами в этих прогонах")

    lines = ["| Анкета | " + " | ".join(a.labels) + " |", "|---|" + "---|" * len(a.labels)]
    for s in stems:
        cells = []
        for lb in a.labels:
            r = results[lb].get(s)
            cells.append("—" if not r else f"{r['passed']}/{r['total']}" + (" ⚠" if r["warning"] else ""))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    print("\n".join(lines))

    for lb in a.labels:
        md = [f"# Проверка по эталону: {lb}", "", "\n".join(lines), ""]
        for s, r in results[lb].items():
            md.append(f"## {s}: {r['passed']}/{r['total']} (тезисов {r['statements']}, {r['seconds']} с)"
                      + (f" — {r['warning']}" if r["warning"] else ""))
            bad = [c for c in r["checks"] if not c["ok"]]
            md += [f"- ✗ {c['desc']} ({c['why']})" for c in bad] or ["- всё пройдено"]
            md.append("")
        (RUNS / lb / "rubric.md").write_text("\n".join(md), encoding="utf-8")
        print(f"\n{lb}: подробности — eval/runs/{lb}/rubric.md")
        for s, r in results[lb].items():
            for c in r["checks"]:
                if not c["ok"]:
                    print(f"  {s}: ✗ {c['desc']}")


if __name__ == "__main__":
    main()

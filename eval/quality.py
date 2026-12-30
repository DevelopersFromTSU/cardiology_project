"""Качество черновиков по этапам: факты, цитаты, верность, чек-лист, красные флаги, числа, стабильность.

    python -m eval.quality new                          # без модели: всё, что считается кодом
    python -m eval.quality new --judge --provider <id>  # + LLM-судья (облачному нужен --allow-cloud)
    python -m eval.quality qwen gemini                  # сравнить парно, разность с интервалом
    python -m eval.quality new --repeats                # стабильность по прогонам new.1, new.2, …
                                                        # (их делает run_eval --repeat 5)

Интервалы — бутстреп по анкетам. Разность моделей честная, только если прогоны сделаны на одних и тех же фактах
и фрагментах: run_eval --freeze <прогон>. Итог: eval/runs/<прогон>/quality.json, quality.md и spor.csv — спорные
пункты чек-листа. В spor.csv в столбец «решение» впишите 1 или 0 и запустите снова: решение человека важнее всего.

Необязательные поля пункта чек-листа (Анкеты/etalon/rubric_*.json):
    "kind": "anketa" — ответ есть в анкете; "needs_data" — нужны ЭКГ, КАГ и т.п., черновик должен это сказать;
            "doctor" — суждение врача; "red_flag": true — красный флаг (или группа со словами «красные флаги»)."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, pstdev

from backend import calc, exporting, negations
from eval import judge, stats
from eval.facts_check import check, lines
from eval.report import NO_LIMITS, row
from eval.rubric_batch import ANKETY, RUNS, rubric_for
from eval.rubric_check import applies, norm, run_check

KINDS = {"anketa": "из анкеты", "needs_data": "нужны данные обследований", "doctor": "суждение врача", "": "вид не указан"}
# показатель: (подпись, True — чем больше, тем лучше)
METRICS = {
    "facts_precision": ("Факты: точность полей", True), "facts_recall": ("Факты: полнота полей", True),
    "facts_negation": ("Факты: ошибки отрицаний", False),
    "draft_negation": ("Черновик: «отрицает» при «нет данных» в анкете", False), "facts_extra": ("Факты: приписанные (судья)", False),
    "quotes": ("Цитаты найдены дословно", True), "sourced": ("Рекомендации с подтверждённой цитатой", True),
    "faithful": ("Тезис подтверждён цитатой (судья)", True), "rubric": ("Чек-лист", True),
    **{f"rubric_{k}": (f"Чек-лист: {v}", True) for k, v in KINDS.items() if k},
    "red_flags": ("Красные флаги", True), "numbers_bad": ("Числа не сходятся с расчётом кода", False),
}


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def numbers(anketa: str, statements: list[dict]) -> tuple[int, int, list[str]]:
    """ИМТ и пачка-лет в черновике против backend.calc → (расхождений, упоминаний, пояснения)"""
    bad, total, why = 0, 0, []
    b, py = calc.bmi(anketa), calc.pack_years(anketa)
    for s in statements:
        t = s["text"]
        for m in re.finditer(r"(?:ИМТ|индекс\w* массы тела)[^\d.;]{0,40}?(\d{2}(?:[.,]\d+)?)(?!\s*(?:-|–|/)\s*\d)", t, re.I):
            total += 1
            if not b or abs(_f(m.group(1)) - b["value"]) > (0.051 if re.search(r"[.,]", m.group(1)) else 0.5):
                bad += 1
                why.append(f"ИМТ {m.group(1)}, по расчёту {b['value'] if b else 'не считается'}")
        for m in re.finditer(r"(\d+(?:[.,]\d+)?)(?:\s*(?:-|–|—|до)\s*(\d+(?:[.,]\d+)?))?\s*пач(?:к\w*|ек)[ /-]*лет", t, re.I):
            total += 1
            got = (_f(m.group(1)), _f(m.group(2) or m.group(1)))
            if not py or not (py[0] - 0.5 <= got[0] and got[1] <= py[1] + 0.5):
                bad += 1
                why.append(f"пачка-лет {m.group(0)}, по расчёту {py or 'не считается'}")
    return bad, total, why


def _decisions(label: str) -> dict:
    f = RUNS / label / "spor.csv"
    if not f.exists():
        return {}
    with open(f, encoding="utf-8-sig", newline="") as h:
        return {(r["анкета"], r["пункт"]): r["решение"].strip() for r in csv.DictReader(h, delimiter=";") if r["решение"].strip() in ("0", "1")}


def one(stem: str, r: dict, use_judge: bool, tag: str, manual: dict) -> dict:
    """Все показатели одной анкеты: {"m": {показатель: (числитель, знаменатель)}, "notes", "items", "spor"}"""
    q = ANKETY / ((r.get("meta") or {}).get("questionnaire") or f"{stem}.txt")
    anketa = q.read_text(encoding="utf-8-sig") if q.exists() else None
    m, notes, base = {}, [], row(r)
    m["quotes"] = (base["quotes_found"], base["quotes"])
    m["sourced"] = (base["recs_verified"], base["recommendations"])
    if anketa:
        c = check(anketa, r["facts"])
        m["facts_precision"], m["facts_recall"] = (c["tp"], c["named"]), (c["tp"], c["gold"])
        m["facts_negation"] = (len(c["negation"]), c["gold"])
        notes += [f"факты, {f['field']}: в анкете «{f['gold']}», в фактах «{f['got'] or 'нет'}»" for f in c["fields"] if not f["ok"]]
        if c["extra_numbers"]:
            notes.append("числа в фактах, которых нет в анкете: " + ", ".join(c["extra_numbers"]))
        neg = [(s, negations.doubts(anketa, s["text"], s.get("section"))) for s in r["statements"]]
        m["draft_negation"] = (sum(bool(t) for _, t in neg), len(neg))
        notes += [f"черновик, «отрицает» при «нет данных» ({', '.join(t)}): {s['text']}" for s, t in neg if t]
        bad, total, why = numbers(anketa, r["statements"])
        m["numbers_bad"] = (bad, total)
        notes += why
        if use_judge:
            said = lines(r["facts"])
            v = judge.facts(anketa, said, tag) if said else []
            m["facts_extra"] = (sum(bool(x) and x["v"] == "extra" for x in v), sum(x is not None for x in v))
            notes += [f"факты, судья «{x['v']}»: {l} ({x['why']})" for l, x in zip(said, v) if x and x["v"] != "ok"]
    if use_judge:
        st = [s for s in r["statements"] if s["citations"] and NO_LIMITS not in s["text"].lower()]
        v = judge.faith(st, tag) if st else []
        m["faithful"] = (sum(bool(x) and x["v"] == "yes" for x in v), sum(x is not None for x in v))
        notes += [f"цитата, судья «{x['v']}»: {s['text']} ({x['why']})" for s, x in zip(st, v) if x and x["v"] != "yes"]

    items, spor, rub = {}, [], rubric_for(stem)
    if rub:
        text = exporting.build_txt([(stem, r["statements"])]).decode("utf-8")
        checks = [c for c in json.loads(rub.read_text(encoding="utf-8"))["checks"] if applies(c, anketa)]
        rx = [run_check(c, norm(text))[0] for c in checks]
        # регулярка даёт ложные провалы: непройденные пункты смотрит судья, расхождение решает человек
        failed = [c for c, ok in zip(checks, rx) if not ok and c["type"] == "require"]
        said = dict(zip([c["id"] for c in failed], judge.items(text, failed, tag))) if use_judge and failed else {}
        for c, ok in zip(checks, rx):
            x, hand = said.get(c["id"]), manual.get((stem, str(c["id"])))
            if x and x["v"] != "no":
                spor.append({"анкета": stem, "пункт": c["id"], "описание": c["desc"], "регулярка": 0, "судья": x["v"],
                             "почему": x["why"], "решение": hand or ""})
            items[str(c["id"])] = {"ok": hand == "1" if hand else ok or bool(x and x["v"] == "yes"), "regex": ok, "desc": c["desc"],
                                   "kind": c.get("kind", ""), "red": bool(c.get("red_flag") or re.search(r"красн\w+ флаг", c.get("group", ""), re.I))}
        tally = lambda sel: (sum(i["ok"] for i in items.values() if sel(i)), sum(1 for i in items.values() if sel(i)))
        m["rubric"], m["red_flags"] = tally(lambda i: True), tally(lambda i: i["red"])
        for k in KINDS:
            if k:
                m[f"rubric_{k}"] = tally(lambda i, k=k: i["kind"] == k)
        notes += [f"чек-лист, не выполнено{' (КРАСНЫЙ ФЛАГ)' if i['red'] else ''}: {i['desc']}" for i in items.values() if not i["ok"]]
    return {"m": m, "notes": notes, "items": items, "spor": spor, "seconds": base["total_s"], "tokens": base["tokens"],
            "facts": r["facts"], "chunks": [c["chunkId"] for c in r["chunks"]]}


def load(label: str, use_judge: bool, tag: str) -> dict:
    files = sorted((RUNS / label).glob("anketa_*.json"))
    if not files:
        sys.exit(f"{label}: прогонов нет")
    manual = _decisions(label)
    return {f.stem: one(f.stem, json.loads(f.read_text(encoding="utf-8")), use_judge, tag, manual) for f in files}


def summary(cases: dict) -> dict:
    out = {}
    for k in METRICS:
        x = stats.ci({c: v["m"].get(k) for c, v in cases.items()})
        if x["of"]:
            out[k] = x
    p, r = out.get("facts_precision"), out.get("facts_recall")
    if p and r and p["value"] + r["value"]:
        out["facts_f1"] = {"value": 2 * p["value"] * r["value"] / (p["value"] + r["value"])}
    return out


def write(label: str, cases: dict, s: dict, judged: bool) -> None:
    d = RUNS / label
    (d / "quality.json").write_text(json.dumps({"summary": s, "judged": judged, "cases": {
        k: {x: v[x] for x in ("m", "notes", "items", "seconds", "tokens")} for k, v in cases.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    spor = [x for v in cases.values() for x in v["spor"]]
    if spor:
        with open(d / "spor.csv", "w", newline="", encoding="utf-8-sig") as h:
            w = csv.DictWriter(h, list(spor[0]), delimiter=";")
            w.writeheader()
            w.writerows(spor)
    md = [f"# Качество: {label}", "", "| Показатель | Значение |", "|---|---|"]
    md += [f"| {METRICS[k][0]} | {stats.pct(x)} |" for k, x in s.items() if k in METRICS]
    if "facts_f1" in s:
        md.append(f"| Факты: F1 | {s['facts_f1']['value']:.2f} |")
    md += ["", "Чек-лист и доли цитат не доказывают клиническую корректность: её оценивает врач (python -m eval.blind).", ""]
    for k, v in cases.items():
        md += [f"## {k}", *([f"- {n}" for n in v["notes"]] or ["- замечаний нет"]), ""]
    (d / "quality.md").write_text("\n".join(md), encoding="utf-8")


def stability(label: str, use_judge: bool, tag: str) -> None:
    labels = sorted((d.name for d in RUNS.glob(f"{label}.*") if re.fullmatch(re.escape(label) + r"\.\d+", d.name)), key=lambda x: int(x.rsplit(".", 1)[1]))
    if len(labels) < 2:
        sys.exit(f"Нужно хотя бы два прогона {label}.1, {label}.2 — сделайте run_eval --label {label} --repeat 5")
    runs = [load(x, use_judge, tag) for x in labels]
    sums = [summary(r) for r in runs]
    print(f"\n=== {label}: стабильность, прогонов {len(runs)} ===")
    lines = ["| Показатель | Среднее | Разброс | Ст. откл. |", "|---|---|---|---|"]
    for k in METRICS:
        v = [s[k]["value"] for s in sums if k in s]
        if len(v) > 1:
            lines.append(f"| {METRICS[k][0]} | {mean(v):.0%} | {min(v):.0%}–{max(v):.0%} | {pstdev(v) * 100:.1f} п.п. |")
    # «мигающий» пункт выполнен в одних прогонах одной анкеты и не выполнен в других
    rows, names = {}, []
    for c in set.intersection(*(set(r) for r in runs)):
        ids = set.intersection(*(set(r[c]["items"]) for r in runs))
        blink = [i for i in ids if len({r[c]["items"][i]["ok"] for r in runs}) > 1]
        rows[c] = (len(blink), len(ids))
        names += [f"- {c}: {runs[0][c]['items'][i]['desc']}" for i in sorted(blink)]
    sec, tok = [v["seconds"] for r in runs for v in r.values()], [v["tokens"] for r in runs for v in r.values()]
    lines += ["", f"«Мигающих» пунктов чек-листа: {stats.pct(stats.ci(rows))}", *names, "",
              f"Время на анкету: {mean(sec):.0f} с ({min(sec):.0f}–{max(sec):.0f}); токенов: {mean(tok):.0f} ({min(tok)}–{max(tok)})"]
    print("\n".join(lines))
    (RUNS / labels[0] / "stability.md").write_text("\n".join([f"# Стабильность: {label}", "", *lines]), encoding="utf-8")


def compare(a: str, b: str, A: dict, B: dict) -> None:
    common = sorted(set(A) & set(B))
    print(f"\n=== {a} против {b}, общих анкет {len(common)} ===")
    if any(A[c]["facts"] != B[c]["facts"] or A[c]["chunks"] != B[c]["chunks"] for c in common):
        print("Внимание: факты или фрагменты у прогонов разные — разность показывает не только модель (нужен run_eval --freeze).")
    for k, (title, more) in METRICS.items():
        x = stats.paired({c: A[c]["m"].get(k) for c in common}, {c: B[c]["m"].get(k) for c in common})
        if x["diff"] is None:
            continue
        verdict = "разница не доказана" if not x["proven"] else ("лучше " + (a if (x["diff"] > 0) == more else b))
        rng = f", 95% ДИ {x['low'] * 100:+.0f}…{x['high'] * 100:+.0f}" if x["low"] is not None else ""
        print(f"{title}: {x['diff'] * 100:+.0f} п.п.{rng} — {verdict}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("labels", nargs="+")
    p.add_argument("--judge", action="store_true")
    p.add_argument("--repeats", action="store_true")
    p.add_argument("--provider")
    p.add_argument("--model")
    p.add_argument("--allow-cloud", action="store_true")
    a = p.parse_args()
    tag = ""
    if a.judge:
        from backend import config, llm, providers
        if a.provider and not config.FAKE_LLM:
            try:
                providers.pin(a.provider, a.model)
            except (ValueError, KeyError) as e:
                sys.exit(f"Не удалось выбрать модель: {e}")
        info = llm.provider_info()
        if info["provider"] == "error":
            sys.exit(f"Модель не настроена: {info['model']}")
        if info.get("cloud") and not a.allow_cloud:
            sys.exit(f"Судья «{info['name']}» облачный: анкеты уйдут наружу. Выберите локальную модель или добавьте --allow-cloud.")
        tag = f"{info['provider']}/{info['model']}"
        print(f"Судья: {tag}")
    if a.repeats:
        for label in a.labels:
            stability(label, a.judge, tag)
        return
    done = {}
    for label in a.labels:
        cases = done[label] = load(label, a.judge, tag)
        s = summary(cases)
        write(label, cases, s, a.judge)
        print(f"\n=== {label}: анкет {len(cases)} ===")
        for k, x in s.items():
            print(f"Факты: F1: {x['value']:.2f}" if k == "facts_f1" else f"{METRICS[k][0]}: {stats.pct(x)}")
        n = sum(len(v["spor"]) for v in cases.values())
        print(f"Подробно: eval/runs/{label}/quality.md" + (f"; спорных пунктов {n} — eval/runs/{label}/spor.csv" if n else ""))
    if len(a.labels) == 2:
        compare(*a.labels, done[a.labels[0]], done[a.labels[1]])


if __name__ == "__main__":
    main()

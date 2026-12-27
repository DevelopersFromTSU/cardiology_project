"""Отчёт по сессии: модель и настройки, токены и стоимость, время по шагам, метрики, что проверить.

    python -m eval.session_report <прогон>                 # все анкеты прогона
    python -m eval.session_report <прогон> anketa_01       # одна анкета

Результат печатается и сохраняется в eval/runs/<прогон>/session_report.md.
Стоимость считается, только если в eval/prices.json заданы цены (образец — prices.example.json).
"""
import json
import sys
from pathlib import Path

from eval.report import row, tokens_total
from backend.prompts import DRAFT_PROMPT, FACTS_PROMPT, SECTIONS_PROMPT

EVAL = Path(__file__).resolve().parent
RUNS = EVAL / "runs"
STEPS = [("facts", "Факты из анкеты"), ("rewrite", "Переписывание запроса"), ("sections", "Выбор разделов"),
         ("draft", "Черновик протокола"), ("other", "Прочее")]
STATUS = {"ok": "подтверждён", "pending": "без проверки по КР", "failed": "ТРЕБУЕТ ПРОВЕРКИ"}


def _head(s: str) -> str:
    return " ".join(s.split())[:60]


def step_of(call: dict) -> str:
    h = call.get("systemHead", "")
    if h == _head(FACTS_PROMPT):
        return "facts"
    if h == _head(DRAFT_PROMPT):
        return "draft"
    if h == _head(SECTIONS_PROMPT):
        return "sections"
    if h.startswith("Ты — ведущий медицинский информатик"):
        return "rewrite"
    return "other"


def load_prices() -> dict:
    f = EVAL / "prices.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def price_for(model: str, prices: dict) -> dict | None:
    for key, p in prices.items():
        if key.lower() in (model or "").lower() and (p.get("prompt_per_1m") or p.get("completion_per_1m")):
            return p
    return None


def tokens_section(results: list[dict], prices: dict) -> list[str]:
    calls = [c for r in results for c in (r.get("calls") or [])]
    if not calls:
        usage = [r["usage"] for r in results]
        tot = sum(u["totalTokens"] for u in usage)
        return ["Журнала вызовов нет (заглушка или старый прогон). Токены только факты + черновик, "
                f"без переписывания запроса: **{tot}**.", ""]
    lines = ["| Шаг | Вызовов | Токены запроса | Токены ответа | Всего | Время, с |",
             "|---|---:|---:|---:|---:|---:|"]
    agg = {k: [0, 0, 0, 0, 0] for k, _ in STEPS}
    for c in calls:
        a = agg[step_of(c)]
        a[0] += 1
        a[1] += c["promptTokens"]
        a[2] += c["completionTokens"]
        a[3] += c["totalTokens"]
        a[4] += c["ms"]
    for key, title in STEPS:
        a = agg[key]
        if a[0]:
            lines.append(f"| {title} | {a[0]} | {a[1]} | {a[2]} | {a[3]} | {a[4] / 1000:.1f} |")
    tot = [sum(agg[k][i] for k in agg) for i in range(5)]
    lines.append(f"| **Итого** | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | **{tot[3]}** | **{tot[4] / 1000:.1f}** |")
    lines.append("")
    if len(results) > 1:
        lines.append(f"В среднем на анкету: {tot[3] / len(results):.0f} токенов.")
        lines.append("")
    cost = 0.0
    cur = ""
    priced = True
    for c in calls:
        p = price_for(c["model"], prices)
        if not p:
            priced = False
            break
        cost += c["promptTokens"] * p.get("prompt_per_1m", 0) / 1e6 + c["completionTokens"] * p.get("completion_per_1m", 0) / 1e6
        cur = p.get("currency", "")
    if priced:
        lines.append(f"Стоимость: **{cost:.2f} {cur}**" + (f" ({cost / len(results):.2f} на анкету)" if len(results) > 1 else ""))
    else:
        lines.append("Стоимость не посчитана: цены для этой модели не заданы в `eval/prices.json` "
                     "(образец — `eval/prices.example.json`).")
    lines.append("")
    return lines


def one(r: dict) -> list[str]:
    m, t = r["meta"], r["timing"]
    x = row(r)
    out = [f"## {m['questionnaire']}", ""]
    out += [f"- Модель: **{m['providerName']}** — `{m['model']}`" + (" (облако)" if m.get("cloud") else ""),
            f"- Коллекция: `{m['collection']}`, фрагментов в контексте: {m['topK']}",
            f"- Дата: {m['date']}" + (f", факты и запрос взяты из прогона `{m['reusedFrom']}`" if m.get("reusedFrom") else ""),
            ""]
    out += ["### Качество (без LLM-судьи)", ""]
    out += [f"- Рекомендаций: {x['recommendations']}, с подтверждённой цитатой: {x['recs_verified']}, без источника: {x['recs_no_source']}",
            f"- Цитат: {x['quotes']}, найдено в указанном фрагменте: {x['quotes_found']}, "
            f"с расхождением в числах: {x['quotes_number_mismatch']}",
            f"- Фрагментов использовано: {x['chunks_cited']} из {x['chunks']}, книг в контексте: {x['books_in_context']}",
            ""]
    out += ["### Время", "",
            f"- Поиск: {t['retrievalMs'] / 1000:.1f} с, генерация: {t['generationMs'] / 1000:.1f} с, "
            f"проверка цитат: {t['verificationMs'] / 1000:.1f} с, **всего {t['totalMs'] / 1000:.1f} с**", ""]
    chunks = {c["chunkId"]: c for c in r["chunks"]}
    bad = [s for s in r["statements"] if s["verification"] == "failed"]
    out += [f"### Что проверить вручную ({len(bad)})", ""]
    if not bad:
        out += ["Все тезисы подтверждены или не требуют сверки с КР.", ""]
    for s in bad:
        why = "нет источника" if not s["citations"] else "цитата не найдена в указанном фрагменте"
        out.append(f"- [{STATUS[s['verification']]}] {s['text'][:200]} — {why}")
        for c in s["citations"][:2]:
            ch = chunks.get(c["chunkId"])
            where = f"{ch['documentTitle']}, с. {ch['page']}" if ch else "несуществующий фрагмент"
            out.append(f"    - «{c['quote'][:120]}» ({where})")
    out.append("")
    out += ["### Поисковый запрос", ""] + [f"> {line}  " for line in str(r["query"]).splitlines()] + [""]
    return out


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    label = sys.argv[1]
    wanted = {a.removesuffix(".json") for a in sys.argv[2:]}
    files = [f for f in sorted((RUNS / label).glob("anketa_*.json")) if not wanted or f.stem in wanted]
    if not files:
        sys.exit(f"Нет результатов в eval/runs/{label}")
    results = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    rows = [row(r) for r in results]
    lines = [f"# Отчёт по сессии «{label}»", "", f"Анкет: {len(results)}", "", "## Токены", ""]
    lines += tokens_section(results, load_prices())
    lines += ["## Сводка метрик", ""]
    rec, ver = sum(x["recommendations"] for x in rows), sum(x["recs_verified"] for x in rows)
    q, qf = sum(x["quotes"] for x in rows), sum(x["quotes_found"] for x in rows)
    nm = sum(x["quotes_number_mismatch"] for x in rows)
    ch, cc = sum(x["chunks"] for x in rows), sum(x["chunks_cited"] for x in rows)
    pct = lambda a, b: f"{a}/{b} ({a / b:.0%})" if b else "нет данных"
    lines += [f"- Рекомендации с подтверждённой цитатой: {pct(ver, rec)}",
              f"- Найденные цитаты: {pct(qf, q)}",
              f"- Цитаты с расхождением в числах: {pct(nm, qf)}",
              f"- Использованные фрагменты: {pct(cc, ch)}",
              f"- Всего токенов: {sum(tokens_total(r) for r in results)}", ""]
    for r in results:
        lines += one(r)
    text = "\n".join(lines)
    out = RUNS / label / "session_report.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()

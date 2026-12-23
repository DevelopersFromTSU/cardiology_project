"""Отчёт по пациенту: анкета -> гипотеза и запросы (LLM) -> поиск по чанкам книг (USER-bge-m3 + реранкер) -> 5 блоков с цитатами (LLM).
Пилот на сценариях: python scripts/report/patient_report.py [--n 6]. Модель: Gemini (GEMINI_MODEL), данные сценариев вымышленные."""
import argparse, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common
from common import BOOKS, QUESTIONS, WORKDIR
import gemini

BLOCKS = [("dx", "1. Предварительный диагноз"), ("exam", "2. Обследования"), ("final", "3. Подтверждение диагноза (критерии)"),
          ("treat", "4. Лечение"), ("follow", "5. Диспансерное наблюдение")]

EMUL = """Ты заполняешь анкету за пациента по описанию клинического случая. Ответь на каждый вопрос анкеты так, как ответил бы сам пациент.
Используй ТОЛЬКО факты из описания, которые пациент мог бы знать и сообщить сам: жалобы, давление и пульс, которые он называет, привычки, лекарства, прежние диагнозы, семейный анамнез.
НЕ включай: данные осмотра врачом, ЭКГ, ЭхоКГ, анализы, диагнозы, которые поставит врач, и всё, о чём анкета не спрашивает.
Если в описании нет ответа на вопрос — пиши «Не знаю / не указано». Ничего не выдумывай.
Формат: для каждого вопроса строка «ВОПРОС: … / ОТВЕТ: …».

ВОПРОСЫ АНКЕТЫ:
{q}

ОПИСАНИЕ СЛУЧАЯ:
{case}"""

PLAN = """Ты кардиолог. По анкете пациента составь план поиска в базе клинических рекомендаций РКО.
Книги базы: {books}.
Верни JSON: {{"hypotheses":[{{"name":"…","why":"…"}}], "books":["…"], "queries":{{"dx":"…","exam":"…","final":"…","treat":"…","follow":"…"}}}}
- hypotheses: 1–3 предварительные гипотезы, ведущая первой, по анкете (без выдумывания данных).
- books: 1–2 названия из списка книг, где искать (дословно).
- queries: по одному поисковому запросу на блок, 1–2 предложения на русском, с названием состояния и важными особенностями пациента из анкеты:
  dx — определение и клиническая картина гипотезы; exam — какие обследования рекомендованы; final — критерии установления диагноза;
  treat — лечение при этом состоянии с учётом особенностей пациента; follow — диспансерное наблюдение и контроль.

АНКЕТА:
{anketa}"""

WRITE = """Ты кардиолог-консультант. Составь предварительный отчёт по пациенту для врача по анкете и пронумерованным фрагментам клинических рекомендаций РКО.
Блоки (поле block): dx — предварительный диагноз; exam — обследования; final — подтверждение диагноза (критерии, что нужно получить по обследованиям); treat — лечение; follow — диспансерное наблюдение.
ПРАВИЛА:
- Диагноз и клинические выводы опирайся на анкету и фрагменты. Данных обследований (ЭКГ, ЭхоКГ, анализов, осмотра) нет: пиши диагноз как предварительный, а лечение и наблюдение — как «если диагноз подтвердится».
- Лечение и наблюдение перечисляй ТОЛЬКО из фрагментов, со ссылкой. Дозы и схемы — только если они есть во фрагменте. Ничего не добавляй из своих знаний.
- Учитывай особенности пациента из анкеты (беременность, возраст, спорт, сопутствующие болезни), если фрагменты их касаются; если фрагмент не про такого пациента — не используй его.
- Каждый тезис блоков exam, final, treat, follow должен иметь источник: n — номер фрагмента, quote — ОДИН непрерывный дословный отрывок этого фрагмента (до 250 символов), символ в символ.
- Блок dx — 1–3 тезиса: гипотеза, на чём она основана в анкете (без цитат допустимо), что исключить. Не выдумывай признаки, которых нет в анкете.
- Каждый блок — 2–6 тезисов, коротко, клиническим языком.
- Отдельно в поле clarify дай 5–10 вопросов пациенту, ответы на которые изменили бы гипотезу, обследования или лечение, а в анкете их нет.
Верни JSON: {{"statements":[{{"block":"dx","text":"…","sources":[{{"n":1,"quote":"…"}}]}}],"clarify":["…"]}}

АНКЕТА:
{anketa}

ГИПОТЕЗЫ: {hyp}

ФРАГМЕНТЫ:
{frags}"""

JUDGE = """Сравни отчёт модели с эталоном (верные ответы эксперта) по каждому блоку.
Оценка блока: 2 — отчёт содержит главное из эталона и не противоречит ему; 1 — частично (часть главного пропущена или другая формулировка); 0 — не совпадает или противоречит эталону.
Блоки без эталона пропусти. Верни JSON: {{"dx":{{"score":0,"note":"…"}}, "exam":…, "final":…, "treat":…, "follow":…}} (note — одна короткая фраза: что совпало или чего нет).

ЭТАЛОН:
{truth}

ОТЧЁТ МОДЕЛИ:
{report}"""


def ask(prompt, tokens=4096, json_mode=True):
    for _ in range(3):
        try:
            r = gemini.ask(prompt, max_tokens=tokens, json_mode=json_mode)
            return r if not json_mode or isinstance(r, (dict, list)) else json.loads(r)
        except Exception as e:
            err = e; time.sleep(3)
    raise err


def norm(s): return re.sub(r"\s+", " ", s).strip().lower()


def run_one(idx, sc):
    data = common.parse_scenario(sc["path"]); data["truth"] = common.truth_llm(sc["path"])
    anketa = ask(EMUL.format(q="\n".join(f"{i+1}. {q}" for i, q in enumerate(QUESTIONS)), case=data["patient"]), 2500, json_mode=False)
    anketa = anketa if isinstance(anketa, str) else json.dumps(anketa, ensure_ascii=False)
    plan = ask(PLAN.format(books="; ".join(BOOKS.values()), anketa=anketa))
    books = [b for b in plan.get("books", []) if b in BOOKS.values()] or None
    frags, seen = [], {}
    for key, _ in BLOCKS:
        for c in idx.search(plan["queries"][key], books=books, top=5):
            if (c["book"], c["id"]) not in seen:
                seen[(c["book"], c["id"])] = len(frags) + 1; frags.append(c)
    ftxt = "\n\n".join(f"[{i+1}] {c['book']}, стр. {c.get('page')}, {c.get('path')}\n{c['text']}" for i, c in enumerate(frags))
    out = ask(WRITE.format(anketa=anketa, hyp="; ".join(h["name"] for h in plan["hypotheses"]), frags=ftxt), 6000)
    bad = total = 0
    for st in out["statements"]:
        for s in st.get("sources", []):
            total += 1
            try: ok = norm(s["quote"]) in norm(frags[s["n"] - 1]["text"])
            except Exception: ok = False
            s["ok"] = ok; bad += not ok
    md = [f"# {sc['topic']} — {sc['name']}", "", "## Анкета (эмуляция по сценарию)", "", anketa, "", f"**Гипотезы:** " + "; ".join(h["name"] + " — " + h["why"] for h in plan["hypotheses"]), f"**Книги поиска:** {books}", ""]
    for key, title in BLOCKS:
        md += [f"## {title}", ""]
        for st in [s for s in out["statements"] if s["block"] == key]:
            refs = "".join(f" [{s['n']}{'' if s['ok'] else '?'}]" for s in st.get("sources", []))
            md.append(f"- {st['text']}{refs}")
        md.append("")
    md += ["## Что уточнить у пациента", ""] + [f"- {q}" for q in out.get("clarify", [])] + ["", "## Источники", ""]
    md += [f"[{i+1}] {c['book']}, стр. {c.get('page')}: {c['text'][:160].replace(chr(10), ' ')}…" for i, c in enumerate(frags)]
    report = "\n".join(md)
    truth = "\n".join(f"{k}: " + " | ".join(v) for k, v in data["truth"].items() if v)
    body = "\n".join(f"{s['block']}: {s['text']}" for s in out["statements"])
    judge = ask(JUDGE.format(truth=truth, report=body), 2000)
    return report, judge, {"quotes": total, "bad_quotes": bad, "books": books, "clarify": out.get("clarify", [])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--names", nargs="*"); a = ap.parse_args()
    S = common.scenarios()
    pick = [("Артериальная гипертония", "8 у беременной"), ("Желудочковые аритмии", "2 удлиненный QT"), ("Фибрилляция предсердий", "5 ФП и тиреотоксикоз"),
            ("Ишемическая болезнь сердца", "1 стабилная стенокардия"), ("Хроническая сердечная недостаточность", "2 ФП блокада ЛНПГ"), ("Дислипидемии", "3 семейная гиперхолестеринемия")]
    S = [s for t, n in pick for s in S if s["topic"] == t and s["name"] == n]
    out = WORKDIR / "pilot"; out.mkdir(exist_ok=True)
    idx = common.Index(); res = {}
    for sc in S:
        t = time.time()
        report, judge, meta = run_one(idx, sc)
        (out / f"{sc['topic']} - {sc['name']}.md").write_text(report, encoding="utf-8")
        res[f"{sc['topic']} / {sc['name']}"] = {"judge": judge, **meta}
        sc_ = {k: v.get("score") for k, v in judge.items() if isinstance(v, dict)}
        print(f"{sc['topic'][:22]:22} {sc['name'][:28]:28} баллы {sc_}  цитат {meta['quotes']}, не найдено {meta['bad_quotes']}, книги {meta['books']}  ({time.time()-t:.0f} с)", flush=True)
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

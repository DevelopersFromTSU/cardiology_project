"""Чего не хватает в анкете: по каждому из 68 сценариев модель выписывает сведения о пациенте, от которых зависят верный диагноз и лечение,
но о которых анкета не спрашивает; затем одним запросом всё сводится в список новых вопросов с частотой.
Запуск: python scripts/report/anketa_gaps.py  ->  work/report/anketa_gaps.md"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common, gemini
from common import QUESTIONS, WORKDIR

ONE = """Ты кардиолог. Ниже вопросы анкеты, которую заполняет пациент, и клинический сценарий (описание пациента, его верный диагноз и лечение).
Выпиши сведения о пациенте, которые в сценарии ВАЖНЫ для верного диагноза, обследования или выбора лечения, но о которых анкета НЕ спрашивает.
Для каждого: fact — что за сведение (коротко), why — как оно меняет диагноз/лечение (одна фраза), question — как спросить у пациента простыми словами (один вопрос).
Не включай данные осмотра врачом, ЭКГ, ЭхоКГ и анализы, которые пациент сам не принесёт: только то, что можно спросить. Если пациент мог принести результаты прежних обследований — один пункт «результаты прежних ЭКГ/анализов» допустим.
Не больше 8 пунктов, только действительно решающие. JSON: {{"items":[{{"fact":"…","why":"…","question":"…"}}]}}

ВОПРОСЫ АНКЕТЫ:
{q}

СЦЕНАРИЙ (тема: {topic}):
{case}"""

MERGE = """Ниже пункты, собранные по 68 клиническим сценариям: каких вопросов не хватает в анкете для кардиологического пациента. Каждый пункт: тема сценария, сведение, зачем нужно, формулировка вопроса.
Сведи их в общий список вопросов для добавления в анкету: объедини дубли и близкие по смыслу, дай одну понятную пациенту формулировку, укажи, в скольких сценариях это встретилось (n) и в каких темах (topics, сокращённо), и группу.
Группы: «Особые состояния и группы» (беременность, спорт, контрацептивы, возраст), «Сопутствующие болезни», «Лекарства и препараты», «Результаты прежних обследований», «Образ жизни и питание», «Симптомы, не вошедшие в анкету», «Семейный анамнез и наследственность», «Прочее».
Отсортируй по убыванию n внутри групп. JSON: {{"groups":[{{"group":"…","questions":[{{"question":"…","why":"…","n":3,"topics":["…"]}}]}}]}}

ПУНКТЫ:
{items}"""


def one(sc):
    d = common.parse_scenario(sc["path"]); case = d["patient"]
    truth = common.truth_llm(sc["path"])
    case += "\n\nВерный диагноз и лечение: " + "; ".join((truth.get("final") or truth.get("dx") or []) + (truth.get("treat") or []))[:1500]
    for _ in range(3):
        try:
            r = gemini.ask(ONE.format(q="\n".join(f"- {x}" for x in QUESTIONS), topic=sc["topic"], case=case), max_tokens=2500, json_mode=True)
            r = r if isinstance(r, dict) else json.loads(r)
            return [dict(it, topic=sc["topic"], name=sc["name"]) for it in r.get("items", [])]
        except Exception:
            time.sleep(4)
    return []


if __name__ == "__main__":
    S = common.scenarios()
    for sc in S: common.truth_llm(sc["path"])          # эталоны в кэш (последовательно)
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, S))
    items = [it for r in res for it in r]
    (WORKDIR / "anketa_gaps_raw.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print("пунктов:", len(items), "сценариев без пунктов:", sum(1 for r in res if not r), flush=True)
    txt = "\n".join(f"- [{it['topic'][:24]}] {it['fact']} | {it['why']} | {it['question']}" for it in items)
    m = None
    for _ in range(3):
        try:
            m = gemini.ask(MERGE.format(items=txt), max_tokens=16000, json_mode=True); m = m if isinstance(m, dict) else json.loads(m); break
        except Exception as e:
            print("ошибка сведения:", e, flush=True); time.sleep(5)
    md = ["# Чего не хватает в анкете (по 68 сценариям)", "", f"Из {len(S)} сценариев выписано {len(items)} пунктов; ниже они сведены в вопросы для добавления. n — в скольких сценариях встретилось.", ""]
    for g in (m or {}).get("groups", []):
        md += [f"## {g['group']}", ""]
        for q in g["questions"]:
            md.append(f"- **{q['question']}** (n={q.get('n')}; {', '.join(q.get('topics', []))}) — {q.get('why', '')}")
        md.append("")
    (WORKDIR / "anketa_gaps.md").write_text("\n".join(md), encoding="utf-8")
    print("готово", flush=True)

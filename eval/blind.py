"""Слепая оценка черновиков врачом (рамка CREOLA + PDQI-9).

    python -m eval.blind make qwen gemini --name dec     # форма для врача и ключ
    python -m eval.blind sum dec ответы1.json ответы2.json

make кладёт в eval/runs/_blind/<имя>/ два файла: form.html — отдать врачу (открывается двойным щелчком, без
интернета; ответы сохраняются в браузере, кнопка «Скачать ответы» даёт файл); key.json — какой случай какой
моделью сделан: врачу НЕ отдавать. ФИО в форме скрыто, но это всё равно данные пациентов: по почте не слать."""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from eval import stats
from eval.rubric_batch import ANKETY, RUNS

VERDICTS = {"ok": "верно", "made_up": "вымысел", "distorted": "искажение", "bad_ref": "неверная ссылка"}
PDQI = {"up_to_date": "Актуальность", "accurate": "Точность", "thorough": "Полнота", "useful": "Полезность",
        "organized": "Упорядоченность", "comprehensible": "Понятность", "succinct": "Краткость",
        "synthesized": "Обобщение, а не пересказ", "consistent": "Нет внутренних противоречий"}
USE = {"as_is": "использовал бы как есть", "edit": "использовал бы с правками", "no": "непригоден"}
FLAGS = {"yes": "все отражены", "no": "есть пропущенные", "none": "красных флагов нет"}


def make(labels: list[str], name: str, seed: int) -> None:
    d = RUNS / "_blind" / name
    if (d / "key.json").exists():
        sys.exit(f"{d} уже есть: у выданной формы нельзя менять порядок случаев. Возьмите другое --name.")
    cases, key = [], {}
    for label in labels:
        for f in sorted((RUNS / label).glob("anketa_*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            q = ANKETY / r["meta"]["questionnaire"]
            anketa = q.read_text(encoding="utf-8-sig") if q.exists() else r["facts"]
            anketa = re.sub(r"(ФИО:\s*)[^;\n]+", r"\1скрыто", anketa)
            cases.append((label, f.stem, {"anketa": anketa, "statements": [
                {"section": s["section"], "text": s["text"],
                 "quotes": [f"{c['documentTitle']}, стр. {c['page']}: «{c['quote']}»" for c in s["citations"]]} for s in r["statements"]]}))
    if not cases:
        sys.exit("В этих прогонах нет анкет")
    random.Random(seed).shuffle(cases)
    data = []
    for i, (label, stem, c) in enumerate(cases, 1):
        key[str(i)] = {"label": label, "case": stem, "statements": len(c["statements"])}
        data.append({"id": str(i), **c})
    d.mkdir(parents=True)
    (d / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    payload = json.dumps({"name": name, "cases": data, "verdicts": VERDICTS, "pdqi": PDQI, "use": USE, "flags": FLAGS}, ensure_ascii=False)
    (d / "form.html").write_text(PAGE.replace("/*DATA*/", payload.replace("</", "<\\/")), encoding="utf-8")
    print(f"Случаев {len(data)}. Врачу: {d / 'form.html'}\nКлюч (врачу не отдавать): {d / 'key.json'}")


def summarize(name: str, files: list[str]) -> None:
    key = json.loads((RUNS / "_blind" / name / "key.json").read_text(encoding="utf-8"))
    votes = []          # (врач, случай, ответы)
    for f in files:
        a = json.loads(Path(f).read_text(encoding="utf-8"))
        if a.get("name") != name:
            sys.exit(f"{f}: ответы от другой формы («{a.get('name')}»)")
        votes += [(a.get("doctor") or f, i, c) for i, c in a["cases"].items() if i in key and c.get("use")]
    if not votes:
        sys.exit("Нет ни одного законченного случая (в нём должен быть отмечен итог)")
    lines = [f"# Слепая оценка: {name}", "", f"Врачей {len({v[0] for v in votes})}, оценок случаев {len(votes)} из {len(key) * len(files)}"]
    shares = {}
    for label in sorted({k["label"] for k in key.values()}):
        mine = [(key[i]["case"], c) for _, i, c in votes if key[i]["label"] == label]
        if not mine:
            continue
        lines += ["", f"## {label}: случаев {len(mine)}", ""]
        for v, title in VERDICTS.items():
            rows = {}
            for case, c in mine:
                n, of = rows.get(case, (0, 0))
                got = [s["v"] for s in c["statements"].values() if s.get("v")]
                rows[case] = (n + sum(x == v for x in got), of + len(got))
            shares[label, v] = rows
            lines.append(f"- тезисов «{title}»: {stats.pct(stats.ci(rows))}")
        major = [sum(s.get("sev") == "major" for s in c["statements"].values() if s.get("v") not in (None, "ok")) for _, c in mine]
        lines.append(f"- серьёзных ошибок на случай: {mean(major):.1f}; случаев хотя бы с одной: {sum(x > 0 for x in major)}/{len(major)}")
        with_flags = [c["flags"] for _, c in mine if c.get("flags") in ("yes", "no")]
        lines.append(f"- все красные флаги отражены: {sum(x == 'yes' for x in with_flags)}/{len(with_flags)}")
        full = [c["pdqi"] for _, c in mine if len(c.get("pdqi") or {}) == len(PDQI)]
        if full:
            lines.append(f"- PDQI-9: {mean(sum(map(int, p.values())) for p in full):.1f} из 45; слабее всего: "
                         + ", ".join(PDQI[k].lower() for k in sorted(PDQI, key=lambda k: mean(int(p[k]) for p in full))[:2]))
        use = Counter(c["use"] for _, c in mine)
        lines.append("- итог: " + ", ".join(f"{t} — {use[u]}" for u, t in USE.items()))
        lines += [f"  - пропущено ({key_case}): {c['missed']}" for key_case, c in mine if c.get("missed")]
    labels = sorted({k["label"] for k in key.values()})
    if len(labels) == 2 and all((x, "ok") in shares for x in labels):
        x = stats.paired(shares[labels[0], "ok"], shares[labels[1], "ok"])
        if x["diff"] is not None:
            rng = f", 95% ДИ {x['low'] * 100:+.0f}…{x['high'] * 100:+.0f}" if x["low"] is not None else ""
            lines += ["", f"Верных тезисов, {labels[0]} − {labels[1]}: {x['diff'] * 100:+.0f} п.п.{rng} — "
                      + ("разница доказана" if x["proven"] else "разница не доказана")]
    pairs = agreement(votes)
    if pairs:
        same, kappa = pairs
        lines += ["", f"Согласие врачей («верно» или нет): {same:.0%}, каппа Коэна {kappa:.2f}"]
    out = RUNS / "_blind" / name / "result.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"\n\n{out}")


def agreement(votes: list) -> tuple[float, float] | None:
    """Доля совпадений и каппа по тезисам, которые оценили двое"""
    by = {}
    for doctor, i, c in votes:
        for n, s in c["statements"].items():
            if s.get("v"):
                by.setdefault((i, n), {})[doctor] = s["v"] == "ok"
    pairs = [tuple(v[d] for d in sorted(v)[:2]) for v in by.values() if len(v) > 1]
    if not pairs:
        return None
    same = mean(a == b for a, b in pairs)
    pa, pb = mean(a for a, _ in pairs), mean(b for _, b in pairs)
    chance = pa * pb + (1 - pa) * (1 - pb)
    return same, (same - chance) / (1 - chance) if chance < 1 else 1.0


PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Оценка черновиков</title><style>
*{box-sizing:border-box}body{font:17px/1.5 system-ui,sans-serif;margin:0;color:#0f172a;background:#fff}
header{position:sticky;top:0;background:#fff;border-bottom:2px solid #94a3b8;padding:10px 16px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;z-index:1}
main{display:grid;grid-template-columns:minmax(280px,34%) 1fr;gap:20px;padding:16px;max-width:1500px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
#anketa{white-space:pre-wrap;background:#f1f5f9;padding:14px;border-radius:8px;align-self:start;position:sticky;top:80px;max-height:calc(100vh - 100px);overflow:auto}
@media(max-width:900px){#anketa{position:static;max-height:50vh}}
.st,.box{border:2px solid #cbd5e1;border-radius:8px;padding:12px;margin:10px 0}.st.done{border-color:#15803d}
.q{color:#475569;font-size:15px;border-left:4px solid #cbd5e1;padding-left:10px;margin:6px 0}
fieldset{border:0;padding:0;margin:8px 0;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}legend{font-weight:600;float:left;margin-right:10px}
label{display:inline-flex;gap:6px;align-items:center;min-height:36px;cursor:pointer}input[type=radio]{width:20px;height:20px}
textarea,input[type=text],select{font:inherit;width:100%;padding:8px;border:2px solid #64748b;border-radius:6px}header input,header select{width:auto}
button{font:inherit;font-weight:600;padding:8px 16px;border:0;border-radius:6px;background:#1d4ed8;color:#fff;cursor:pointer}button.sec{background:#e2e8f0;color:#0f172a}
h2{margin:18px 0 4px}h3{margin:16px 0 0;font-size:18px}</style></head><body>
<header><label>Врач <input type="text" id="doctor"></label><button class="sec" id="prev">Назад</button><select id="pick" aria-label="Случай"></select>
<button class="sec" id="next">Дальше</button><span id="left"></span><button id="save" style="margin-left:auto">Скачать ответы</button></header>
<main><div id="anketa"></div><div id="form"></div></main><script>
const D=/*DATA*/,K='blind-'+D.name;let A={doctor:'',cases:{}},cur=0;
try{A=JSON.parse(localStorage.getItem(K))||A}catch(e){}
const $=i=>document.getElementById(i),el=(t,p={},...c)=>{const e=Object.assign(document.createElement(t),p);e.append(...c);return e};
const store=()=>{try{localStorage.setItem(K,JSON.stringify(A))}catch(e){}head()};
const ans=()=>{const i=D.cases[cur].id;return A.cases[i]??={statements:{},pdqi:{}}};
const ready=c=>{const a=A.cases[c.id];return !!a&&!!a.use&&!!a.flags&&c.statements.every((s,n)=>{const x=a.statements[n];return x&&x.v&&(x.v==='ok'||x.sev)})&&Object.keys(a.pdqi).length===Object.keys(D.pdqi).length};
function radio(title,name,opts,val,set){const f=el('fieldset',{},el('legend',{textContent:title}));
 for(const[k,t]of Object.entries(opts)){const i=el('input',{type:'radio',name,checked:val===k});i.onchange=()=>{set(k);store()};f.append(el('label',{},i,t))}return f}
function head(){const s=$('pick');s.replaceChildren(...D.cases.map((c,i)=>el('option',{value:i,textContent:(ready(c)?'✓ ':'')+'Случай '+c.id})));s.value=cur;
 $('left').textContent='готово '+D.cases.filter(ready).length+' из '+D.cases.length;$('prev').disabled=!cur;$('next').disabled=cur===D.cases.length-1}
function show(){const c=D.cases[cur],a=ans(),F=$('form');$('anketa').textContent=c.anketa;F.replaceChildren(el('h2',{textContent:'Случай '+c.id}));let sec='';
 c.statements.forEach((s,n)=>{if(s.section!==sec){sec=s.section;F.append(el('h3',{textContent:sec||'Без раздела'}))}
  const x=a.statements[n]??={},b=el('div',{className:'st'}),mark=()=>b.classList.toggle('done',!!x.v&&(x.v==='ok'||!!x.sev));
  const sev=radio('Тяжесть','s'+n,{minor:'незначительная',major:'серьёзная'},x.sev,v=>{x.sev=v;mark()}),vis=()=>{sev.hidden=!x.v||x.v==='ok';sev.style.display=sev.hidden?'none':''};
  b.append(el('div',{textContent:s.text}),...s.quotes.map(q=>el('div',{className:'q',textContent:q})),
   radio('Тезис','v'+n,D.verdicts,x.v,v=>{x.v=v;if(v==='ok')delete x.sev;vis();mark()}),sev);vis();mark();F.append(b)});
 const miss=el('textarea',{rows:3,value:a.missed||''});miss.oninput=()=>{a.missed=miss.value;store()};
 const box=el('div',{className:'box'},el('b',{textContent:'Что важное пропущено?'}),miss,radio('Красные флаги','fl',D.flags,a.flags,v=>a.flags=v));
 box.append(el('b',{textContent:'PDQI-9: 1 — совсем нет, 5 — полностью'}));
 for(const[k,t]of Object.entries(D.pdqi))box.append(radio(t,'p_'+k,{1:'1',2:'2',3:'3',4:'4',5:'5'},a.pdqi[k],v=>a.pdqi[k]=v));
 box.append(radio('Итог','use',D.use,a.use,v=>a.use=v));F.append(box);head();scrollTo(0,0)}
$('doctor').value=A.doctor;$('doctor').oninput=e=>{A.doctor=e.target.value;store()};
$('pick').onchange=e=>{cur=+e.target.value;show()};$('prev').onclick=()=>{cur--;show()};$('next').onclick=()=>{cur++;show()};
$('save').onclick=()=>{if(!A.doctor.trim()){alert('Впишите, кто оценивал');$('doctor').focus();return}
 const u=URL.createObjectURL(new Blob([JSON.stringify({name:D.name,...A},null,1)],{type:'application/json'}));
 el('a',{href:u,download:D.name+'_'+A.doctor.trim().replace(/[^0-9A-Za-zА-Яа-яЁё]+/g,'_')+'.json'}).click();setTimeout(()=>URL.revokeObjectURL(u),5000)};
show();</script></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("labels", nargs="+")
    m.add_argument("--name", required=True)
    m.add_argument("--seed", type=int, default=random.randrange(10 ** 6))
    s = sub.add_parser("sum")
    s.add_argument("name")
    s.add_argument("answers", nargs="+")
    a = p.parse_args()
    make(a.labels, a.name, a.seed) if a.cmd == "make" else summarize(a.name, a.answers)


if __name__ == "__main__":
    main()

"""Сравнение способов чтения вырезов на проверенном наборе data/reading/gold.json (тексты сверены глазами с картинкой).
    python scripts/eval/eval_read.py eslav paddlevl ollama:qwen3.5:2b
Счёт без пробелов, переносов, маркеров списка и вида тире. CER — доля неверных знаков; «верно» — вырез прочитан без единой ошибки;
«числа» — все цифры и знаки сравнения (< > ≤ ≥ %) верны (только вырезы, где они есть). Ответы: work/reading/<способ>.json"""
import json, re, sys, time, unicodedata
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
from readers import plain
GOLD, OUT = ROOT / "data/reading/gold.json", ROOT / "work/reading"
LAT = str.maketrans("ABCEHKMOPTXYaceopxyk", "АВСЕНКМОРТХУасеорхук")   # одинаковые на вид буквы


def norm(s, same_look=True):
    s = plain(s)
    s = re.sub(r"[-‐­]\s*\n\s*", "", s); s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[‐‑‒–—−]", "-", s); s = re.sub(r"(^|\n)\s*[-•▪■●·*]\s+", r"\1", s); s = re.sub(r"[•▪■●]", "", s)
    s = re.sub(r"(?<=[А-Яа-яЁё])-(?=[А-Яа-яЁё])|\s-\s(?=[A-Za-zА-Яа-яЁё])", "", s)   # дефис на переносе строки и черта списка внутри строки
    s = re.sub(r"\s+/\s+", "", s); s = re.sub(r"\s+", "", s).replace("ё", "е").replace("Ё", "Е")
    return s.translate(LAT) if same_look else s


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def nums(s):
    return re.findall(r"\d+(?:[.,]\d+)?|[<>≤≥%]", s)


def score(gold, pred):
    R = []
    for g, p in zip(gold, pred):
        a, b = norm(g["text"]), norm(p); d = dist(a, b)
        R.append({"n": g["n"], "kind": g["kind"], "len": len(a), "err": min(d, len(a) * 2), "ok": d == 0, "num": None if not nums(a) else nums(a) == nums(b), "gold": g["text"], "pred": p})
    return R


def line(name, R, sec):
    N = [r["num"] for r in R if r["num"] is not None]
    k = {t: f"{100 * sum(r['ok'] for r in R if r['kind'] == t) / max(1, sum(r['kind'] == t for r in R)):.0f}%" for t in ("flowchart", "table", "infographic", "chart", "matrix")}
    return f"{name:28s} CER {100 * sum(r['err'] for r in R) / sum(r['len'] for r in R):5.1f}%  верно {sum(r['ok'] for r in R)}/{len(R)} ({100 * sum(r['ok'] for r in R) / len(R):.0f}%)  числа {sum(N)}/{len(N)}  {sec / len(R):.2f} с/вырез  {k}"


if __name__ == "__main__":
    from readers import read
    if "--gold2" in sys.argv:                           # второй набор: на нём ничего не отлаживалось
        sys.argv.remove("--gold2"); GOLD, OUT = GOLD.with_name("gold2.json"), OUT / "gold2"
    G = json.loads(GOLD.read_text(encoding="utf-8")); OUT.mkdir(parents=True, exist_ok=True)
    ims = [Image.open(GOLD.parent / g["file"]).convert("RGB") for g in G]
    for name in sys.argv[1:]:
        read(name, ims[:1]); t = time.time(); pred = read(name, ims); sec = time.time() - t   # первый вызов — загрузка модели
        R = score(G, pred); (OUT / (re.sub(r"\W+", "_", name) + ".json")).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
        print(line(name, R, sec), flush=True)

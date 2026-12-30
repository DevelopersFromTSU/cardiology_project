"""Кто лучше находит ошибки чтения: вторая модель перечитывает (PP-OCRv5) или вторая VLM оценивает готовый ответ.
Оценка двумя способами: fit — насколько вероятен каждый кусочек ответа, если модель смотрит на этот вырез (берём самый сомнительный);
ask — вопрос «совпадает ли текст с картинкой, да или нет», берём вероятность «да».
    python scripts/eval/eval_judge.py --judge=Qwen/Qwen3.5-0.8B --of=paddlevl,paddlevl_models_reading_v1
Порог выбирается на первом наборе (gold.json), честные цифры — на втором (gold2.json)."""
import json, sys
from pathlib import Path
import torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/pipeline"), str(ROOT / "scripts/eval")]
import readers as R, text_repair as T
from eval_read import norm
ASK = "На картинке написано:\n{}\n\nСовпадает ли этот текст с картинкой буква в букву? Ответь одним словом: да или нет."


def load(repo, lora=None):
    if repo not in R._m:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        d = R._snap(repo); cuda = torch.cuda.is_available() and "--cpu" not in sys.argv
        m = AutoModelForImageTextToText.from_pretrained(d, dtype=torch.bfloat16 if cuda else torch.float32)
        if lora:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, str(ROOT / lora)).merge_and_unload()
        R._m[repo] = (AutoProcessor.from_pretrained(d), m.to("cuda" if cuda else "cpu").eval())
    return R._m[repo]


def head(m, x, keep):
    """Выход модели только в нужных местах: по всем сразу не помещается в 4 ГБ."""
    core = m.model(**x, use_cache=False).last_hidden_state
    return m.lm_head(core[keep]).float()


@torch.inference_mode()
def judge(ims, texts, repo, lora=None, batch=8):
    pr, m = load(repo, lora); tk = pr.tokenizer; tk.padding_side = "left"; order = sorted(range(len(ims)), key=lambda i: ims[i].width * ims[i].height + 99 * len(texts[i])); fit, ask = [0.0] * len(ims), [0.0] * len(ims)
    yes, no = ([tk(w, add_special_tokens=False)["input_ids"][0] for w in ws] for ws in (("да", "Да"), ("нет", "Нет")))
    ev = lambda i, q: [{"role": "user", "content": [{"type": "image", "image": R._up(ims[i].convert("RGB"), 96)}, {"type": "text", "text": q}]}]
    arg = dict(add_generation_prompt=True, tokenize=False, enable_thinking=False)
    for s in range(0, len(order), batch):
        ix = order[s:s + batch]; pic = [ev(i, "")[0]["content"][0]["image"] for i in ix]
        P = [pr.apply_chat_template(ev(i, R.PROMPT), **arg) for i in ix]; n = [len(tk(texts[i], add_special_tokens=False)["input_ids"]) for i in ix]
        x = pr(text=[p + texts[i] for p, i in zip(P, ix)], images=pic, return_tensors="pt", padding=True).to(m.device); L = x["input_ids"].shape[1]
        keep = torch.zeros_like(x["input_ids"], dtype=torch.bool)
        for r, k in enumerate(n):
            keep[r, L - k - 1:L - 1] = True
        lp = head(m, x, keep).softmax(-1); y = torch.cat([x["input_ids"][r, L - k:] for r, k in enumerate(n)]); p = lp[torch.arange(len(y)), y].split(n)
        for i, q in zip(ix, p):
            fit[i] = float(q.min()) if len(q) else 0.0
        x = pr(text=[pr.apply_chat_template(ev(i, ASK.format(texts[i])), **arg) for i in ix], images=pic, return_tensors="pt", padding=True).to(m.device)
        keep = torch.zeros_like(x["input_ids"], dtype=torch.bool); keep[:, -1] = True; z = head(m, x, keep).softmax(-1)
        for i, q in zip(ix, z):
            a, b = float(q[yes].sum()), float(q[no].sum()); ask[i] = a / (a + b + 1e-9)
    return fit, ask


def auc(s, ok):
    """Доля пар «верный — ошибочный», где верному поставлена оценка выше: 1 — идеально, 0,5 — наугад."""
    a, b = [x for x, o in zip(s, ok) if o], [x for x, o in zip(s, ok) if not o]
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / max(1, len(a) * len(b))


if __name__ == "__main__":
    opt = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d); repo, lora = opt("judge", "Qwen/Qwen3.5-0.8B"), opt("lora", None); lim = int(opt("n", 0)) or None
    S = {}
    for of in opt("of", "paddlevl_models_reading_v1").split(","):
        for w, gp in (("", "gold.json"), ("gold2/", "gold2.json")):
            f = ROOT / f"work/reading/{w}{of}_full.json"
            if not f.exists():
                continue
            G = json.loads((ROOT / "data/reading" / gp).read_text(encoding="utf-8"))[:lim]; F = json.loads(f.read_text(encoding="utf-8"))[:lim]; tx = [x[0] for x in F]
            es = [r["pred"] for r in json.loads((ROOT / f"work/reading/{w}eslav.json").read_text(encoding="utf-8"))[:lim]]
            fit, ask = judge([Image.open(ROOT / "data/reading" / g["file"]) for g in G], tx, repo, lora)
            b = lambda t: T.bare(T.repair(t)["text"]); S[of, w] = {"ok": [norm(g["text"]) == norm(t) for g, t in zip(G, tx)], "fit": fit, "ask": ask, "own": [min(x[1] or [0]) for x in F], "es": [1.0 if b(e) == b(t) else 0.0 for e, t in zip(es, tx)], "n": [g["n"] for g in G]}
    (ROOT / "work/reading/judge.json").write_text(json.dumps({"|".join(k): v for k, v in S.items()}), encoding="utf-8")
    for (of, w), d in S.items():
        bad = [i for i, o in enumerate(d["ok"]) if not o]; print(f"\n{of} | {'набор 2' if w else 'набор 1'}: ошибочных {len(bad)} из {len(d['ok'])}")
        for k, name in (("es", "PP-OCRv5 перечитала"), ("own", "уверенность самой модели"), ("fit", "VLM: вероятность ответа"), ("ask", "VLM: вопрос да/нет")):
            r = sorted(range(len(bad and d['ok'])), key=lambda i: d[k][i]); need = {q: next((j + 1 for j in range(len(r)) if sum(not d["ok"][i] for i in r[:j + 1]) >= q * len(bad)), 0) for q in (0.8, 0.9, 1)} if bad else {}
            print(f"   {name:26s} различает {auc(d[k], d['ok']):.2f}" + (f"; помечено {sum(v == 0 for v in d[k])}, поймано {sum(d[k][i] == 0 for i in bad)}" if k == "es" else f"; чтобы поймать 80/90/100% ошибок, надо пометить {need.get(0.8)}/{need.get(0.9)}/{need.get(1)}"))

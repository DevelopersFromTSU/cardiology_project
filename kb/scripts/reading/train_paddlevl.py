"""Дообучение PaddleOCR-VL 1.8 читать наши вырезы: LoRA поверх языковой части, базовая модель не меняется.
Помещается в видеокарту 4 ГБ. Данные — scripts/reading/make_train.py, проверочный набор в обучении не участвует.
    python scripts/reading/train_paddlevl.py --minutes 25 --out models/reading/v1
Веса сохраняются каждые --save шагов; прервать можно в любой момент (Ctrl+C), последнее сохранение остаётся.
Проверка: python scripts/eval/eval_read.py paddlevl paddlevl:models/reading/v1"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
os.environ["USE_HUB_KERNELS"] = "0"      # не подгружать из сети готовый ускоренный код: он не нужен
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pipeline"))
import readers as R

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="work/reading/train/train.jsonl"); ap.add_argument("--out", default="models/reading/v1"); ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--batch", type=int, default=4); ap.add_argument("--acc", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--ckpt", action="store_true", help="экономить видеопамять ценой скорости"); ap.add_argument("--log", type=int, default=25)
ap.add_argument("--steps", type=int, default=0, help="остановиться после стольких шагов (для пробы)"); ap.add_argument("--save", type=int, default=200); ap.add_argument("--max-area", type=int, default=160000)
ap.add_argument("--start", default="", help="продолжить с этой добавки, например models/reading/v1 (сама она не меняется)")
a = ap.parse_args(); random.seed(0); torch.manual_seed(0)
D = [json.loads(l) for l in (ROOT / a.data).read_text(encoding="utf-8").splitlines()]; base = (ROOT / a.data).parent
val, D = D[:64], D[64:]                                             # отложенные вырезы: следим, что ошибка падает не только на обученных
pr, m = R.paddlevl_load(); pr.tokenizer.padding_side = "right"
from peft import LoraConfig, PeftModel, get_peft_model
names = sorted({n.split(".")[-1] for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and "visual" not in n and "vision" not in n and "lm_head" not in n})
m = PeftModel.from_pretrained(m, str(ROOT / a.start), is_trainable=True) if a.start else get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=r"^(?!.*(visual|vision)).*\.(" + "|".join(n for n in names if n.endswith("proj")) + ")$"))
m.print_trainable_parameters(); m.config.use_cache = False
if a.ckpt:
    m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
for p in m.parameters():
    if p.requires_grad:
        p.data = p.data.float()
P = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.01); eos = pr.tokenizer.eos_token_id


def load(r):
    im = R._up(Image.open(base / r["file"]).convert("RGB"), 96)
    return im if im.width * im.height <= a.max_area else im.resize((int(im.width * (k := math.sqrt(a.max_area / im.width / im.height))), int(im.height * k)), Image.LANCZOS)


def collate(rs):
    X = [pr.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": load(r)}, {"type": "text", "text": "OCR:"}]}], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt") for r in rs]
    A = [pr.tokenizer(r["text"], add_special_tokens=False)["input_ids"] + [eos] for r in rs]; L = max(x["input_ids"].shape[1] + len(t) for x, t in zip(X, A)); out = {}
    for k in X[0]:
        if X[0][k].dim() == 2 and X[0][k].shape == X[0]["input_ids"].shape:             # всё, что идёт по токенам: дополняем ответом и заполнителем
            pad = pr.tokenizer.pad_token_id if k == "input_ids" else 0
            out[k] = torch.stack([torch.cat([x[k][0], torch.tensor(t if k == "input_ids" else [1 if k == "attention_mask" else 0] * len(t)), torch.full((L - x[k].shape[1] - len(t),), pad)]) for x, t in zip(X, A)])
        else:
            out[k] = torch.cat([x[k] for x in X])
    out["labels"] = torch.stack([torch.cat([torch.full((x["input_ids"].shape[1],), -100), torch.tensor(t), torch.full((L - x["input_ids"].shape[1] - len(t),), -100)]) for x, t in zip(X, A)])
    return {k: v.to(m.device) for k, v in out.items()}


def loss_of(b):
    """Ошибка только по знакам ответа: словарь 100 тысяч, по всем позициям он один занимает больше гигабайта."""
    b = dict(b); y = b.pop("labels")[:, 1:]; core = m.base_model.model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = core.model(**b, use_cache=False).last_hidden_state[:, :-1]; z = core.lm_head(h[y != -100])
    return torch.nn.functional.cross_entropy(z.float(), y[y != -100])


@torch.no_grad()
def check():
    m.eval(); s = sum(loss_of(collate(val[i:i + 8])).item() for i in range(0, 64, 8)) / 8; m.train(); return s


def batches():
    while True:
        random.shuffle(D)
        for s in range(0, len(D) - 255, 256):                      # в пачку — вырезы близкого размера: меньше пустого заполнения
            part = sorted(D[s:s + 256], key=lambda r: len(r["text"])); bs = [part[i:i + a.batch] for i in range(0, 256, a.batch)]; random.shuffle(bs); yield from bs


print(f"до обучения: ошибка на отложенных {check():.4f}", flush=True)
t0, step, run, it, seen = time.time(), 0, 0.0, batches(), 0
while (time.time() - t0) / 60 < a.minutes and not (a.steps and step >= a.steps):
    left = min(1, (time.time() - t0) / 60 / a.minutes)              # шаг обучения: разгон 5% времени, затем плавно до нуля
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (step + 1) / 30) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * left)))
    for _ in range(a.acc):
        l = loss_of(collate(next(it))) / a.acc; l.backward(); run += l.item(); seen += a.batch
    torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
    if step % a.log == 0:
        print(f"шаг {step}, вырезов {seen}, {(time.time() - t0) / 60:.2f} мин, ошибка {run / a.log:.4f}, память {torch.cuda.max_memory_allocated() // 2**20} МБ", flush=True); run = 0.0
    if step % a.save == 0:
        m.save_pretrained(ROOT / a.out); print(f"  сохранено, на отложенных {check():.4f}", flush=True)
m.save_pretrained(ROOT / a.out)
print(f"готово: шагов {step}, вырезов {seen}, на отложенных {check():.4f}, веса {ROOT / a.out}", flush=True)

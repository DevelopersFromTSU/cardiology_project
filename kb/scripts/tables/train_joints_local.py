"""Дообучение LoRA на стыках таблиц на своём ноутбуке (4 ГБ видеопамяти): Qwen3-1.7B в 4 бита.

Запуск из корня проекта (нужны torch, transformers, peft, bitsandbytes из .venv):
    ../.venv/Scripts/python.exe scripts/tables/train_joints_local.py --data v8 --out models/joints_v8_q17
Модель берётся из кэша Hugging Face (HF_HOME), при первом запуске скачивается (~4 ГБ).
После КАЖДОГО прохода адаптер сохраняется в <out>/epoch_N, а лог — в <out>/log.txt: остановить и посмотреть можно в любой момент.
Проверка после каждого прохода — те же 46 стыков отложенных книг (<data>_test.jsonl).
Qwen3-1.7B — модель с режимом рассуждений: в запросе отключаем (enable_thinking=False), и при обучении, и при проверке.
"""
import argparse, json, re, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--data", default="v8", help="префикс файлов work/joints_data/<data>_train.jsonl и <data>_test.jsonl")
ap.add_argument("--out", default="models/joints_v8_q17")
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--accum", type=int, default=16, help="примеров на один шаг оптимизатора (батч 1 × accum)")
ap.add_argument("--maxlen", type=int, default=1800)
ap.add_argument("--lr", type=float, default=2e-4)
a = ap.parse_args()

out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
logfile = (out / "log.txt").open("a", encoding="utf-8")


def log(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    logfile.write(line + "\n"); logfile.flush()


read = lambda f: [json.loads(l) for l in (ROOT / "work/joints_data" / f).read_text(encoding="utf-8").splitlines() if l]
train, test = read(f"{a.data}_train.jsonl"), read(f"{a.data}_test.jsonl")
tok = AutoTokenizer.from_pretrained(a.model)
chat = lambda ex: tok.apply_chat_template(ex["messages"][:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()      # без этого с gradient checkpointing градиентов нет («does not require grad»)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))


def encode(ex):
    p = tok(chat(ex), add_special_tokens=False)["input_ids"]
    r = tok(ex["messages"][1]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (p + r)[-a.maxlen:], ([-100] * len(p) + r)[-a.maxlen:]      # длинный вход режем с начала: ответ и конец вопроса важнее


data = [encode(x) for x in train]
log(f"примеров {len(train)}, проверочных {len(test)}, самый длинный пример {max(len(i) for i, _ in data)} токенов, модель {a.model}")


@torch.no_grad()
def evaluate(title, show=False):
    model.eval(); ok = tp = fp = nsplit = colok = bad = 0
    for ex in test:
        x = tok(chat(ex), return_tensors="pt", add_special_tokens=False).to(model.device)
        text = tok.decode(model.generate(**x, max_new_tokens=40, do_sample=False)[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
        gold = json.loads(ex["messages"][1]["content"])
        m = re.search(r"split|new_row", text)
        pred = m.group(0) if m else None
        bad += pred is None
        ok += pred == gold["answer"]
        if gold["answer"] == "split":
            nsplit += 1; tp += pred == "split"
            try: colok += sorted(json.loads(text[text.index("{"):text.rindex("}") + 1])["cols"]) == gold["cols"]
            except Exception: pass
        else:
            fp += pred == "split"
        if show and pred != gold["answer"]:
            log(f'   ошибка: {ex["book"][:30]} стр.{ex["pages"]}  эталон={gold["answer"]}  модель={text.strip()}')
    log(f"{title}: верно {ok}/{len(test)}; разрезанные найдены {tp}/{nsplit}, ложных split {fp}, колонки верно {colok}/{nsplit}, не разобрано {bad}")
    model.train()


params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
steps_total = a.epochs * -(-len(data) // a.accum)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 6) * 0.5 * (1 + __import__("math").cos(3.14159265 * s / steps_total)))
scaler = torch.amp.GradScaler("cuda")
model.train()
evaluate("ДО обучения")
step, started = 0, time.time()
for epoch in range(1, a.epochs + 1):
    order = torch.randperm(len(data)).tolist()
    total = 0.0
    for k, i in enumerate(order, 1):
        ids, labels = (torch.tensor([v], device=model.device) for v in data[i])
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, labels=labels).loss / a.accum
        scaler.scale(loss).backward()
        total += loss.item() * a.accum
        if k % a.accum == 0 or k == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
    log(f"проход {epoch}/{a.epochs}: потери {total / len(order):.4f}, прошло {(time.time() - started) / 60:.1f} мин, память {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ")
    evaluate(f"после прохода {epoch}", show=epoch == a.epochs)
    model.save_pretrained(out / f"epoch_{epoch}")
tok.save_pretrained(out)
log("готово:", out)

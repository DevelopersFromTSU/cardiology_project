"""Проверка всей цепочки на одной книге: таблицы с названиями и сносками -> модель решает стыки -> склейка.

Два шага (первому нужен pymupdf из CardiologyV2, второму torch из этого проекта):
    /d/PythonProject/CardiologyV2/.venv/Scripts/python.exe scripts/tables/check_book.py extract "Книга"
    python scripts/tables/check_book.py run "Книга" models/joints_lora_v7_real [--offload]
    (--offload: часть слоёв модели в оперативной памяти; включается и сама, если видеопамяти не хватило)
Берёт work/rko_books/, work/tables_grid_rko/, work/joints_data_rko/ (разметка нужна только для сравнения).
Результат в work/model_check/<книга>/: book.json, tables.txt, figures/*.png
"""
import json, re, sys
from pathlib import Path
from carry_rule import join_parts
from make_dataset_v3 import example

ROOT = Path(__file__).resolve().parents[2]
NOTE = re.compile(r"^(Примечани|Ключ|Комментари|\*)")
flat = lambda s: " ".join(s.split())


def blocks(page):
    return [(b[1], b[3], flat(b[4])) for b in sorted(page.get_text("blocks"), key=lambda b: b[1]) if flat(b[4]) and not flat(b[4]).isdigit()]


def extract(book):
    import pymupdf
    doc = pymupdf.open(ROOT / "work/rko_books" / f"{book}.pdf")
    grid = json.loads((ROOT / "work/tables_grid_rko" / f"{book}.json").read_text(encoding="utf-8"))
    out = ROOT / "work/model_check" / book
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tables, figures = [], {}
    for t in grid["tables"]:
        first, last = t["parts"][0], t["parts"][-1]
        page = doc[first["page"] - 1]
        caption = next((s for _, _, s in blocks(page) if s.startswith("Рис.")), "")
        # рамка из одной ячейки на странице с подписью «Рис.» — блок схемы, а не таблица: сохраняем страницу картинкой
        if not t["title"] and caption and len(first["rows"]) == 1 and len(first["rows"][0]) == 1:
            if first["page"] not in figures:
                name = f"figures/p{first['page']}.png"
                page.get_pixmap(dpi=130).save(out / name)
                figures[first["page"]] = {"page": first["page"], "caption": caption, "file": name}
            continue
        title = t["title"]
        if not title:                                   # нумерованный заголовок раздела прямо над таблицей
            above = [s for y0, y1, s in blocks(page) if y1 <= first["bbox"][1] + 2]
            if above and re.match(r"^\d+\.\s", above[-1]):
                title = above[-1]
        notes = []
        for y0, y1, s in blocks(doc[last["page"] - 1]):
            if y0 >= last["bbox"][3] - 2:
                if not NOTE.match(s):
                    break
                notes.append(s)
        tables.append({"title": title, "pages": t["pages"], "parts": t["parts"], "notes": notes})
    data = {"book": book, "tables": tables, "figures": list(figures.values())}
    (out / "book.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    joints = sum(len(t["parts"]) - 1 for t in tables)
    print(f"таблиц {len(tables)}, стыков {joints}, рисунков-схем {len(figures)} -> {out}")


def load_model(adapter, offload):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True, llm_int8_enable_fp32_cpu_offload=offload)
    where = {"device_map": "auto", "max_memory": {0: "2.6GiB", "cpu": "10GiB"}} if offload else {"device_map": {"": 0}}
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, torch_dtype=torch.float16, **where)
    return tok, PeftModel.from_pretrained(model, str(adapter)).eval()


def run(book, adapter, offload=False):
    """offload=True: часть слоёв лежит в оперативной памяти (медленнее, зато не упирается в 4 ГБ видеокарты)."""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch

    out = ROOT / "work/model_check" / book
    data = json.loads((out / "book.json").read_text(encoding="utf-8"))
    truth = json.loads((ROOT / "work/joints_data_rko" / f"{book}.json").read_text(encoding="utf-8"))["real"]
    truth = {tuple(r["pages"]): r["label"] for r in truth if r["kind"] == "joint" and not r.get("skip")}

    try:
        tok, model = load_model(adapter, offload)
    except torch.cuda.OutOfMemoryError:
        print("видеопамяти не хватило, часть слоёв уходит в оперативную память")
        torch.cuda.empty_cache()
        tok, model = load_model(adapter, True)

    text, right, total = [], 0, 0
    for n, t in enumerate(data["tables"], 1):
        rows = t["parts"][0]["rows"]
        for pa, pb in zip(t["parts"], t["parts"][1:]):
            q = example(pa["rows"], pb["rows"][0], "new_row", [])["messages"][:1]
            prompt = tok.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
            x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=40, do_sample=False)
            reply = tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            m = re.search(r"split|new_row", reply)
            answer = m.group(0) if m else "new_row"
            key = (pa["page"], pb["page"])
            gold = truth.get(key)
            total += gold is not None
            right += gold == answer
            print(f"таблица {n}, стр. {key[0]}→{key[1]}: модель {reply}  | разметка {gold}")
            rows = join_parts(rows, pb["rows"], answer)
        text += ["", f"=== {t['title'] or '(без названия)'}  [стр. {', '.join(map(str, t['pages']))}]"]
        text += [" | ".join(flat(c["text"]) or "(пусто)" for c in sorted(row, key=lambda c: c["col_from"])) for row in rows]
        text += t["notes"]
    text += ["", *[f"[рисунок, стр. {f['page']}] {f['caption']} -> {f['file']}" for f in data["figures"]]]
    (out / "tables.txt").write_text("\n".join(text) + "\n", encoding="utf-8-sig")
    print(f"стыков верно {right}/{total}; таблицы: {out / 'tables.txt'}")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    else:
        run(sys.argv[2], Path(sys.argv[3]).resolve(), offload="--offload" in sys.argv)

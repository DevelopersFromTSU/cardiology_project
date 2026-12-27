"""Векторная база с нуля, полностью локально (CPU + оперативная память): 10 PDF -> книги -> векторы в Qdrant.

    python scripts/pipeline/build_all.py                       # все PDF из pipeline/data, коллекция rko_local
    python scripts/pipeline/build_all.py --only "Нарушения липидного"   # книги, в имени которых есть эта строка
    python scripts/pipeline/build_all.py --summaries           # + резюме разделов (ollama:qwen3.5:4b, ~40 с на раздел)
    python scripts/pipeline/build_all.py --stages vectors      # только загрузить готовые книги в Qdrant

Этапы на книгу — те же, что у build_book.py, но без облака: картинки `--vision cv` (OCR + OpenCV, тип картинки —
qwen3.5:4b в Ollama), стыки таблиц `--joints rule` (код). Каждая книга собирается отдельным процессом, журнал —
<папка книги>/build.log. Готовая книга (есть final/chunks.jsonl) повторно не собирается, пока не задан --force.

Куда пишется: книги — kb/work/local/<книга> (--out), чтобы не трогать базу в work/pipeline и сравнить старую с новой;
векторы — коллекция rko_local (--collection), рядом с rko_guidelines. Из work/pipeline переносится только работа людей:
ручные правки (edits.json, figure_fixes.json), отметки «сверено» (figures_checked.json) и эталон стыков (joints.json).
Облачные кэши (vision_cache, joints_cache) и резюме от Gemini не переносятся.

Нужно: Ollama с qwen3.5:4b (тип картинки, резюме), Qdrant (localhost:6333), веса deepvk/USER-bge-m3 в HF_HOME.
Видеокарта не используется (CUDA_VISIBLE_DEVICES пустой), если не задан --gpu."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PDFS = ROOT.parent / "pipeline/data"
HUMAN = ["edits.json", "figure_fixes.json", "figures_checked.json", "joints.json"]


class Ctx:
    """То, что ждут summaries.run и vectors.sync от задачи сервиса: журнал и ход работы."""
    def __init__(self, name):
        self.name = name

    def log(self, text):
        print(f"  [{self.name[:30]}] {text}", flush=True)

    def progress(self, done, total):
        if done == total or done % 20 == 0:
            print(f"  [{self.name[:30]}] {done}/{total}", flush=True)


def build(pdf, out, force):
    """Одна книга отдельным процессом: память OCR и моделей освобождается между книгами."""
    if (out / "final/chunks.jsonl").exists() and not force:
        print(f"{pdf.stem}: уже собрана, пропуск (--force — собрать заново)", flush=True)
        return None
    out.mkdir(parents=True, exist_ok=True)
    old = ROOT / "work/pipeline" / pdf.stem
    for name in HUMAN:
        if (old / name).exists() and not (out / name).exists():
            shutil.copy2(old / name, out / name)
    t = time.time()
    print(f"{pdf.stem}: сборка…", flush=True)
    with open(out / "build.log", "w", encoding="utf-8") as logf:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/pipeline/build_book.py"), str(pdf), "--out", str(out),
                            "--vision", "cv", "--joints", "rule"], stdout=logf, stderr=subprocess.STDOUT, env=os.environ)
    sec = time.time() - t
    if r.returncode:
        tail = (out / "build.log").read_text(encoding="utf-8").strip().splitlines()[-5:]
        raise RuntimeError(f"{pdf.stem}: сборка упала (код {r.returncode}), конец build.log:\n  " + "\n  ".join(tail))
    return sec


def stats(out):
    ch = [json.loads(x) for x in open(out / "final/chunks.jsonl", encoding="utf-8")]
    q = json.loads((out / "final/quality.json").read_text(encoding="utf-8"))["chunks"]
    figs = sum(1 for x in open(out / "final/objects.jsonl", encoding="utf-8") if json.loads(x)["type"] == "figure")
    return {"chunks": len(ch), "review": sum(1 for v in q.values() if v["needs_review"]), "figures": figs}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdfs", default=str(PDFS), help="папка с PDF (по умолчанию pipeline/data)")
    ap.add_argument("--out", default=str(ROOT / "work/local"), help="куда писать книги (по умолчанию kb/work/local)")
    ap.add_argument("--collection", default="rko_local", help="коллекция Qdrant (по умолчанию rko_local)")
    ap.add_argument("--only", nargs="+", metavar="СТРОКА", help="только книги, в имени которых есть одна из строк")
    ap.add_argument("--stages", default="books,vectors", help="books, summaries, vectors через запятую")
    ap.add_argument("--summaries", action="store_true", help="добавить этап summaries (резюме разделов локальной моделью)")
    ap.add_argument("--text-model", default="ollama:qwen3.5:4b", help="модель резюме (по умолчанию ollama:qwen3.5:4b)")
    ap.add_argument("--recreate", action="store_true", help="пересоздать коллекцию Qdrant")
    ap.add_argument("--force", action="store_true", help="собрать книги заново, даже если они готовы")
    ap.add_argument("--gpu", action="store_true", help="разрешить видеокарту для векторов")
    a = ap.parse_args()
    stages = set(a.stages.split(",")) | ({"summaries"} if a.summaries else set())

    if not a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_root = Path(a.out).resolve()
    os.environ["KB_BOOKS"] = str(out_root)                 # store, summaries и vectors читают книги отсюда
    os.environ["KB_COLLECTION"] = a.collection
    os.environ["KB_LLM_TEXT"] = a.text_model               # резюме — локальная модель, что бы ни стояло в настройках сайта
    os.environ["KB_LLM_VISION"] = "cv"

    pdfs = sorted(Path(a.pdfs).glob("*.pdf"))
    if a.only:
        pdfs = [p for p in pdfs if any(s.lower() in p.stem.lower() for s in a.only)]
    if not pdfs:
        sys.exit(f"нет PDF в {a.pdfs}" + (f" с {a.only}" if a.only else ""))
    t0 = time.time()
    times = {}

    if "books" in stages:
        for pdf in pdfs:
            times[pdf.stem] = build(pdf, out_root / pdf.stem, a.force)

    sys.path[:0] = [str(ROOT / "scripts/kb"), str(ROOT / "scripts/pipeline")]
    import _env  # noqa: F401  — .env.kb (HF_HOME, QDRANT_URL); KB_BOOKS выше уже задан и не перетирается
    import store

    ids = {store.nfc(d.name): i for i, d in store._dirs().items()}
    books = [(ids[store.nfc(p.stem)], out_root / p.stem) for p in pdfs if store.nfc(p.stem) in ids]

    if "summaries" in stages:
        import summaries
        for i, d in books:
            t = time.time()
            r = summaries.run(Ctx(d.name), i)
            print(f"{d.name}: резюме написано {r['written']} за {(time.time() - t) / 60:.0f} мин", flush=True)

    if "vectors" in stages:
        import vectors
        cl = vectors.client()
        vectors.ensure(cl, a.recreate)
        for i, d in books:
            t = time.time()
            r = vectors.sync(store.nfc(d.name), store.read(d, "chunks.jsonl"), store.read(d, "quality.json")["chunks"])
            print(f"{d.name}: в Qdrant {r['total']} чанков, обновлено {r['updated']}, удалено {r['deleted']} "
                  f"({time.time() - t:.0f} с)", flush=True)
        print(f"коллекция «{a.collection}»: точек {cl.count(a.collection).count}", flush=True)

    print("\nкнига                                              сборка   чанков  проверить  рисунков")
    for p in pdfs:
        d = out_root / p.stem
        if (d / "final/quality.json").exists():
            s = stats(d); sec = times.get(p.stem)
            print(f"{p.stem[:48]:48} {'—' if sec is None else f'{sec / 60:5.1f} мин':>9} {s['chunks']:7} {s['review']:10} {s['figures']:9}")
    print(f"всего {(time.time() - t0) / 60:.0f} мин")


if __name__ == "__main__":
    main()

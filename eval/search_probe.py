"""Проба поиска: какие фрагменты КР находят запросы с разными целями — без вызова LLM и без правок базы.

Запуск из корня проекта (нужен Qdrant: bash start.sh или docker compose ... up -d):
    python -m eval.search_probe Анкеты/anketa_11.txt
    python -m eval.search_probe Анкеты/anketa_11.txt --old "Стабильная стенокардия ФК 2 3 ИБС ..."
    python -m eval.search_probe Анкеты/anketa_12.txt --k 6 --no-rerank

Что делает:
  1. По правилам (без модели) собирает 2–4 запроса из анкеты: «красные флаги и маршрут»,
     «диагностика по жалобе», «факторы риска»; при --old добавляет старый запрос для сравнения.
  2. Для каждого показывает найденные фрагменты: книга, страница, тема, начало текста и пометки
     [SCORE-таблица], [дубль], [unknown_book].
  3. Итог: есть ли среди найденного фрагменты про ОКС / госпитализацию / тропонин / обследование.
Результат печатается и сохраняется в eval/probes/<анкета>.md
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "eval" / "probes"

# ---------- запросы по правилам (прототип для «красных флагов», собираемых кодом) ----------

def _answers(text: str) -> str:
    """Только ответы пациента, без формулировок вопросов (в вопросах есть слова «боли», «одышка»…)."""
    return "\n".join(l[6:].strip() for l in text.splitlines() if l.startswith("ОТВЕТ:"))


def _answer_to(text: str, question_part: str) -> str:
    """Ответ на вопрос, содержащий question_part (первый найденный)."""
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("ВОПРОС:") and question_part.lower() in l.lower():
            for nxt in lines[i + 1:i + 3]:
                if nxt.startswith("ОТВЕТ:"):
                    return nxt[6:].strip()
    return ""


NEW_OR_WORSE = r"раньше не было|впервые|недавно|появил|стал[оаи]? чаще|чаще|участил|усилил|хуже|в покое|ночью|не проход"
DECOMP = r"просыпа\w* от нехват|нехватк\w* воздуха|подушк|до колен|прибавил|набрал|отека\w*|отёк\w*"


def build_queries(text: str) -> list[tuple[str, str]]:
    a = _answers(text).lower()
    pain_yes = _answer_to(text, "давящие, жгучие").lower().startswith("да")
    pain_txt = _answer_to(text, "Опишите боль").lower()
    dysp_txt = _answer_to(text, "в какие моменты тяжело дышать").lower()
    meds = _answer_to(text, "Перечислите названия препаратов").lower()
    q: list[tuple[str, str]] = []

    if pain_yes:
        if re.search(NEW_OR_WORSE, pain_txt):
            q.append(("Красные флаги: боль в груди",
                      "впервые возникшая и прогрессирующая стенокардия нестабильная стенокардия острый коронарный "
                      "синдром без подъема сегмента ST показания к госпитализации высокочувствительный тропонин ЭКГ"))
            q.append(("Маршрут: подозрение на ОКС",
                      "тактика ведения при подозрении на острый коронарный синдром показания для госпитализации "
                      "стратификация риска неблагоприятного исхода инвазивная стратегия сроки коронарографии"))
        q.append(("Диагностика: боль в груди",
                  "подозрение на ишемическую болезнь сердца боль в груди при нагрузке первичное обследование ЭКГ "
                  "ЭхоКГ нагрузочная проба КТ-коронарография предтестовая вероятность"))
    if dysp_txt and not dysp_txt.startswith("нет"):
        if re.search(DECOMP, dysp_txt) and not re.search(r"отёков нет|отеков нет|не отекают", dysp_txt):
            q.append(("Маршрут: декомпенсация СН",
                      "острая декомпенсация сердечной недостаточности показания для госпитализации неотложная помощь "
                      "первичная оценка в стационаре"))
            q.append(("Красные флаги: одышка/застой",
                      "острая декомпенсация сердечной недостаточности ортопноэ пароксизмальная ночная одышка "
                      "периферические отеки прибавка массы тела показания к госпитализации"))
        q.append(("Диагностика: одышка",
                  "диагностика хронической сердечной недостаточности одышка при нагрузке NT-proBNP ЭхоКГ "
                  "фракция выброса левого желудочка"))
    if re.search(r"диклофенак|ибупрофен|нимесулид|кетопрофен|напроксен|мелоксикам|нпвп", meds):
        q.append(("Безопасность: НПВП",
                  "нестероидные противовоспалительные препараты НПВП при сердечной недостаточности задержка натрия "
                  "и жидкости не рекомендуются"))
    rf = []
    if re.search(r"курю|курит|пачк|сигарет", a) and "никогда не курил" not in a:
        rf.append("курение отказ от курения")
    if "гипертон" in a or re.search(r"1[4-9]\d/\d{2,3}", a):
        rf.append("артериальная гипертензия целевое АД")
    m = re.search(r"рост:?\s*(\d{3})\D+вес:?\s*(?:около\s*)?(\d{2,3})", a)
    if m and int(m.group(2)) / (int(m.group(1)) / 100) ** 2 >= 30:
        rf.append("ожирение снижение массы тела")
    if rf:
        q.append(("Факторы риска", " ".join(rf) + " коррекция факторов риска сердечно-сосудистых заболеваний"))
    return q


# ---------- пометки найденных фрагментов ----------

KEY = {
    "ОКС/нестабильная": r"острый коронарн|\bокс\b|нестабильн\w* стенокард|без подъема сегмента st|оксбпst",
    "госпитализация": r"госпитализ",
    "тропонин": r"тропонин",
    "ЭКГ/нагрузочные пробы": r"нагрузочн\w* (проб|тест)|стресс-|экг",
    "КТ-КАГ/коронарография": r"коронарограф|кт-коронар|кт коронар",
    "ЭхоКГ": r"эхокг|эхокардиограф",
    "NT-proBNP": r"nt-?probnp|натрийуретич",
    "декомпенсация СН": r"декомпенсац|острая сердечная недостаточн",
    "НПВП": r"нпвп|нестероидн",
}


def topic(text: str) -> str:
    m = re.search(r"Тема:\s*([^\n]+)", text)
    return m.group(1).strip() if m else ""


def flags(hit: dict, seen_texts: dict) -> list[str]:
    t = hit.get("text", "")
    f = []
    if "Шкала SCORE" in t or re.search(r"Условия: \[(Мужчины|Женщины|Легенда риска)", t):
        f.append("SCORE-таблица")
    if hit.get("book") in (None, "", "unknown_book"):
        f.append("unknown_book")
    body = re.sub(r"\W+", " ", re.sub(r"Трактат:[^\n]*", "", t)).lower()[:400]
    if body in seen_texts:
        f.append(f"дубль [{seen_texts[body]}]")
    return f


_ce = {}


def _rrf_points(retriever, query: str, limit: int):
    embed, _ = retriever.get_models()
    out = embed.encode([query], return_dense=True, return_sparse=True)
    sparse = out["lexical_weights"][0]
    m = retriever.models
    return retriever.qdrant.query_points(
        collection_name=retriever.COLLECTION_NAME,
        prefetch=[
            m.Prefetch(query=out["dense_vecs"][0].tolist(), using="dense", limit=80),
            m.Prefetch(query=m.SparseVector(indices=[int(i) for i in sparse], values=[float(v) for v in sparse.values()]),
                       using="sparse", limit=80),
        ],
        query=m.RrfQuery(rrf=m.Rrf()), limit=limit, with_payload=True,
    ).points


def _hit(p, score):
    return {"text": p.payload.get("text", ""), "page": str(p.payload.get("page", "—")), "score": score,
            "book": p.payload.get("book", "unknown_book")}


def search(retriever, query: str, k: int, rerank: bool, reranker: str | None = None) -> list[dict]:
    if reranker:  # тот же RRF-кандидатный список (80), но другой реранкер, без склейки соседей
        from sentence_transformers import CrossEncoder

        if reranker not in _ce:
            print(f"⏳ Загрузка реранкера {reranker}…", flush=True)
            _ce[reranker] = CrossEncoder(reranker)
        pts = _rrf_points(retriever, query, 80)
        sc = _ce[reranker].predict([[query, p.payload.get("text", "")] for p in pts])
        ranked = sorted(zip(pts, sc), key=lambda x: x[1], reverse=True)[:k]
        return [_hit(p, round(float(s), 3)) for p, s in ranked]
    if rerank:
        return retriever.hybrid_search(search_query=query, top_k=k)
    # порядок RRF (dense + sparse) без реранкера — чтобы видеть, что делает реранкер
    return [_hit(p, round(p.score, 4)) for p in _rrf_points(retriever, query, k)]


def books_report(retriever) -> str:
    """Сколько фрагментов у каждой книги в коллекции и что лежит под unknown_book."""
    counts: dict[str, int] = {}
    unknown_samples: list[str] = []
    unknown_keys: dict[str, int] = {}
    offset = None
    while True:
        pts, offset = retriever.qdrant.scroll(collection_name=retriever.COLLECTION_NAME, limit=512, offset=offset,
                                              with_payload=True, with_vectors=False)
        for p in pts:
            b = p.payload.get("book") or "unknown_book"
            counts[b] = counts.get(b, 0) + 1
            if b == "unknown_book":
                for key in p.payload:
                    unknown_keys[key] = unknown_keys.get(key, 0) + 1
                if len(unknown_samples) < 5:
                    unknown_samples.append(f"стр. {p.payload.get('page')}: " + " ".join(p.payload.get("text", "").split())[:150])
        if offset is None:
            break
    lines = ["# Книги в коллекции " + retriever.COLLECTION_NAME, "", "| Книга | Фрагментов |", "|---|---|"]
    lines += [f"| {b} | {n} |" for b, n in sorted(counts.items(), key=lambda x: -x[1])]
    if "unknown_book" in counts:
        lines += ["", "Поля у фрагментов unknown_book: " + ", ".join(f"{k} ({v})" for k, v in sorted(unknown_keys.items())),
                  "", "Примеры:"] + [f"- {x}" for x in unknown_samples]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("anketa", nargs="?", help="файл анкеты, например Анкеты/anketa_11.txt")
    ap.add_argument("--old", help="старый поисковый запрос (из вкладки «Запросы», шаг 2) для сравнения")
    ap.add_argument("--k", type=int, default=6, help="фрагментов на запрос (по умолчанию 6)")
    ap.add_argument("--no-rerank", action="store_true", help="порядок без реранкера (только RRF)")
    ap.add_argument("--show", type=int, default=220, help="сколько символов текста фрагмента печатать")
    ap.add_argument("--reranker", help="другой реранкер для сравнения, например BAAI/bge-reranker-v2-m3")
    ap.add_argument("--books", action="store_true", help="только статистика книг в коллекции (и что такое unknown_book)")
    args = ap.parse_args()
    if args.books:
        from backend import rag

        report = books_report(rag._retriever())
        print(report)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "books.md").write_text(report, encoding="utf-8")
        print(f"\nСохранено: {(OUT_DIR / 'books.md').relative_to(ROOT)}")
        return

    if not args.anketa:
        sys.exit("Укажите файл анкеты (или --books)")
    path = Path(args.anketa)
    text = path.read_text(encoding="utf-8-sig")
    queries = build_queries(text)
    if args.old:
        queries.append(("Старый запрос (для сравнения)", args.old))
    if not queries:
        sys.exit("По правилам не собрано ни одного запроса — в анкете нет жалоб, на которые они настроены.")

    from backend import rag  # retriever: подключение к Qdrant и модели — как в стенде

    retriever = rag._retriever()
    lines = [f"# Проба поиска — {path.name}", "",
             f"Коллекция: {retriever.COLLECTION_NAME}; фрагментов на запрос: {args.k}; "
             f"реранкер: {args.reranker or ('нет (RRF)' if args.no_rerank else 'как в стенде, bge-reranker-base')}", ""]
    total_found: dict[str, set] = {}
    for name, q in queries:
        hits = search(retriever, q, args.k, not args.no_rerank, args.reranker)
        seen: dict[str, int] = {}
        found = set()
        lines += [f"## {name}", "", f"Запрос: `{q}`", ""]
        for i, h in enumerate(hits, 1):
            fl = flags(h, seen)
            body = re.sub(r"\W+", " ", re.sub(r"Трактат:[^\n]*", "", h.get("text", ""))).lower()[:400]
            seen.setdefault(body, i)
            t = h.get("text", "")
            for kname, rx in KEY.items():
                if re.search(rx, t, re.I):
                    found.add(kname)
            snippet = " ".join(re.sub(r"Трактат:[^\n]*", "", t).split())[: args.show]
            lines.append(f"{i}. **{h.get('book')}**, стр. {h.get('page')} · {h.get('score')}"
                         + (f" · `{'`, `'.join(fl)}`" if fl else ""))
            if topic(t):
                lines.append(f"   - Тема: {topic(t)}")
            lines.append(f"   - {snippet}…")
        lines += ["", "Есть про: " + (", ".join(sorted(found)) or "ничего из ключевого"), ""]
        total_found[name] = found
    lines += ["## Итог", ""]
    for name, f in total_found.items():
        lines.append(f"- {name}: {', '.join(sorted(f)) or '—'}")
    report = "\n".join(lines)
    print(report)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = ("_" + args.reranker.split("/")[-1]) if args.reranker else ("_norerank" if args.no_rerank else "")
    out = OUT_DIR / f"{path.stem}{suffix}.md"
    out.write_text(report, encoding="utf-8")
    print(f"\nСохранено: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Прогон анкет через backend.drafting.build_draft с сохранением всех промежуточных данных.

Запуск из корня проекта:
    python -m eval.run_eval --label old
    python -m eval.run_eval --label new --collection <имя_коллекции> --reuse old

--reuse берёт факты и поисковый запрос из прошлого прогона, чтобы между прогонами
отличалась только база (а не случайность переписывания запроса).
--freeze берёт из прошлого прогона и факты, и найденные фрагменты: так сравнивают модели черновика между собой.
--repeat 5 делает пять прогонов <label>.1 … <label>.5 для проверки стабильности (eval.quality --repeats).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "eval" / "runs"


STEP_NAMES = {
    "facts": "1. Извлечение фактов из анкеты",
    "rewrite": "2. Переписывание поискового запроса",
    "sections": "2а. Выбор разделов",
    "draft": "3. Черновик",
    "draft_retry": "3а. Черновик, повтор (ответ был не JSON)",
}


def write_prompt_log(path: Path, name: str, calls: list) -> None:
    """Читаемая копия всего, что ушло в модель и что она вернула: eval/runs/<прогон>/<анкета>.llm.md"""
    if not calls:
        return
    fence = "````"
    lines = [f"# Запросы к модели — {name}", "",
             "Каждый вызов: системная инструкция (промпт), сообщение и ответ модели — дословно.", ""]
    for c in calls:
        title = STEP_NAMES.get(c.get("step"), c.get("step") or "вызов")
        lines += [f"## {title}", "",
                  f"- Модель: {c.get('model') or '—'} ({c.get('provider') or '—'}), "
                  f"температура {c.get('temperature')}, предел ответа {c.get('maxTokens', '—')}",
                  f"- Токены: запрос {c.get('promptTokens', 0)}, ответ {c.get('completionTokens', 0)}; "
                  f"время {round((c.get('ms') or 0) / 1000)} с; символов в запросе {c.get('promptChars', 0)}"]
        if c.get("error"):
            lines.append(f"- **Ошибка:** {c['error']}")
        if "system" not in c:
            lines += ["", "_Тексты не сохранялись (LLM_LOG_PROMPTS=0)._", ""]
            continue
        for head, key in (("Системная инструкция", "system"), ("Сообщение", "prompt"), ("Ответ модели", "answer")):
            lines += ["", f"### {head}", "", fence + "text", c.get(key) or "", fence]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="имя прогона, папка в eval/runs/")
    p.add_argument("--collection", help="коллекция Qdrant (по умолчанию из .env)")
    p.add_argument("--reuse", help="имя прогона, из которого взять факты и запросы")
    p.add_argument("--freeze", help="имя прогона, из которого взять факты и фрагменты (сравнение моделей черновика)")
    p.add_argument("--repeat", type=int, default=0, metavar="N", help="сделать N прогонов: <label>.1 … <label>.N")
    p.add_argument("--questionnaires", default=str(ROOT / "Анкеты"))
    p.add_argument("--force", action="store_true", help="перезаписать готовые результаты")
    p.add_argument("--provider", help="id провайдера из интерфейса (по умолчанию — выбранный там сейчас)")
    p.add_argument("--model", help="модель из списка провайдера (по умолчанию выбранная в интерфейсе)")
    p.add_argument("--only", nargs="+", metavar="АНКЕТА", help="только эти анкеты, например: anketa_01")
    p.add_argument("--limit", type=int, help="взять только первые N анкет")
    p.add_argument("--allow-cloud", action="store_true", help="разрешить облачную модель (по умолчанию только local)")
    p.add_argument("--search", choices=["chapters", "vectors", "old"],
                   help="поиск: новая база с выбором разделов моделью, новая база без выбора, прежняя база (по умолчанию из .env)")
    p.add_argument("--query-mode", choices=["intents", "llm"],
                   help="поиск: intents — запросы с целями по правилам (по умолчанию), llm — один запрос от модели")
    args = p.parse_args()
    if args.reuse and args.freeze:
        sys.exit("--reuse и --freeze вместе не нужны: --freeze уже берёт факты")

    import os

    if args.reuse:  # из старого прогона берётся один запрос модели — значит, режим llm
        os.environ["RAG_QUERY_MODE"] = "llm"
    elif args.query_mode:
        os.environ["RAG_QUERY_MODE"] = args.query_mode
    if args.search or args.collection:  # своя коллекция бывает только у прежнего поиска
        os.environ["RAG_SEARCH"] = args.search or "old"
    from backend import config, drafting, llm, providers, rag
    from backend.prompts import FACTS_PROMPT

    # retriever при импорте перезаписывает переменные окружения значениями из .env,
    # поэтому импортируем его ДО проверки провайдера и до первого вызова модели.
    collection = "fake"
    if not config.FAKE_RAG and config.RAG_SEARCH != "old":
        collection = f"rko_guidelines ({config.RAG_SEARCH})"
    elif not config.FAKE_RAG:
        retriever = rag._retriever()
        if args.collection:
            retriever.COLLECTION_NAME = args.collection
        collection = retriever.COLLECTION_NAME

    if not config.FAKE_LLM:
        try:  # закрепляем пару на весь прогон: переключение в интерфейсе не должно менять модель на ходу
            if args.provider:
                providers.pin(args.provider, args.model)
            else:
                providers.pin()
                if args.model:
                    providers.pin(providers.active()[0]["id"], args.model)
        except (ValueError, KeyError) as e:
            sys.exit(f"Не удалось выбрать модель: {e}")
    info = llm.provider_info()
    if info["provider"] == "error":
        sys.exit(f"Модель не настроена: {info['model']}")
    if info.get("cloud") and not args.allow_cloud:
        sys.exit(f"«{info['name']}» ({info['model']}) — облачная модель, истории болезни уйдут наружу. "
                 "Выберите локальную модель (--provider/--model или в интерфейсе) или добавьте --allow-cloud.")

    files = sorted(Path(args.questionnaires).glob("anketa_*.txt"))
    if not files:
        sys.exit(f"Нет анкет anketa_*.txt в {args.questionnaires}")

    if args.only:
        wanted = {w.removesuffix(".txt") for w in args.only}
        files = [f for f in files if f.stem in wanted]
        if not files:
            sys.exit(f"Среди анкет нет: {', '.join(args.only)}")
    if args.limit:
        files = files[:args.limit]

    try:  # журнал вызовов модели (токены переписывания запроса не попадают в usage черновика)
        from pipeline.pipeline3_retrieve import llm_client
    except Exception:
        llm_client = None

    original_generate, original_rewrite = llm.generate, rag.rewrite_query
    original_search = rag.search_intents, rag.search
    failed = []

    labels = [f"{args.label}.{i}" for i in range(1, args.repeat + 1)] if args.repeat else [args.label]
    for label, f in [(label, f) for label in labels for f in files]:
        out_dir = RUNS / label
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{f.stem}.json"
        if out.exists() and not args.force:
            print(f"{f.stem}: уже есть, пропуск")
            continue
        llm.generate, rag.rewrite_query = original_generate, original_rewrite
        rag.search_intents, rag.search = original_search
        try:
            if args.reuse or args.freeze:
                old = json.loads((RUNS / (args.reuse or args.freeze) / f"{f.stem}.json").read_text(encoding="utf-8"))

                def generate(prompt, system, temperature=0.2, _old=old):
                    if system == FACTS_PROMPT:
                        usage = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "model": ""}
                        return {"text": _old["facts"], "usage": usage, "ms": 0}
                    return original_generate(prompt, system, temperature)

                llm.generate = generate
                rag.rewrite_query = lambda facts, _q=old["query"]: _q
                if args.freeze:
                    rag.search_intents = rag.search = lambda *_, _c=old["chunks"]: [{**c, "cited": False} for c in _c]

            print(f"{f.stem}: прогон...", flush=True)
            if llm_client:
                llm_client.reset_calls()
            full_calls: list = []
            try:
                with llm.capture() as full_calls:
                    result = drafting.build_draft(f.read_text(encoding="utf-8-sig"), [])
            finally:  # полный запрос сохраняем и при ошибке — по нему видно, что ушло в модель
                write_prompt_log(out_dir / f"{f.stem}.llm.md", f.stem, full_calls)
            result["calls"] = llm_client.calls_snapshot() if llm_client else []
            result["llmCalls"] = full_calls
            result["meta"] = {
                "questionnaire": f.name,
                "date": datetime.now().isoformat(timespec="seconds"),
                "provider": info["provider"],
                "providerName": info["name"],
                "model": info["model"],
                "cloud": bool(info.get("cloud")),
                "collection": collection,
                "topK": config.DRAFT_TOP_K,
                "queryMode": os.getenv("RAG_QUERY_MODE") or "intents",
                "reranker": os.getenv("RERANKER_MODEL") or "BAAI/bge-reranker-v2-m3",
                "reusedFrom": args.reuse or args.freeze,
                "frozen": bool(args.freeze),
            }
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{f.stem}: готово за {result['timing']['totalMs'] / 1000:.0f} с")
        except Exception as e:  # одна упавшая анкета не должна останавливать прогон
            failed.append(f"{label}/{f.stem}")
            print(f"{f.stem}: ОШИБКА {type(e).__name__}: {e}")

    llm.generate, rag.rewrite_query = original_generate, original_rewrite
    rag.search_intents, rag.search = original_search
    if failed:
        sys.exit(f"Не обработаны: {', '.join(failed)}")


if __name__ == "__main__":
    main()

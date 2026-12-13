"""Прогон анкет через backend.drafting.build_draft с сохранением всех промежуточных данных.

Запуск из корня проекта:
    python -m eval.run_eval --label old
    python -m eval.run_eval --label new --collection <имя_коллекции> --reuse old

--reuse берёт факты и поисковый запрос из прошлого прогона, чтобы между прогонами
отличалась только база (а не случайность переписывания запроса).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "eval" / "runs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="имя прогона, папка в eval/runs/")
    p.add_argument("--collection", help="коллекция Qdrant (по умолчанию из .env)")
    p.add_argument("--reuse", help="имя прогона, из которого взять факты и запросы")
    p.add_argument("--questionnaires", default=str(ROOT / "Анкеты"))
    p.add_argument("--force", action="store_true", help="перезаписать готовые результаты")
    p.add_argument("--provider", help="id провайдера из интерфейса (по умолчанию — выбранный там сейчас)")
    p.add_argument("--model", help="модель из списка провайдера (по умолчанию выбранная в интерфейсе)")
    p.add_argument("--only", nargs="+", metavar="АНКЕТА", help="только эти анкеты, например: anketa_01")
    p.add_argument("--limit", type=int, help="взять только первые N анкет")
    p.add_argument("--allow-cloud", action="store_true", help="разрешить облачную модель (по умолчанию только local)")
    args = p.parse_args()

    from backend import config, drafting, llm, providers, rag
    from backend.prompts import FACTS_PROMPT

    # retriever при импорте перезаписывает переменные окружения значениями из .env,
    # поэтому импортируем его ДО проверки провайдера и до первого вызова модели.
    collection = "fake"
    if not config.FAKE_RAG:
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

    out_dir = RUNS / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    original_generate, original_rewrite = llm.generate, rag.rewrite_query
    failed = []

    for f in files:
        out = out_dir / f"{f.stem}.json"
        if out.exists() and not args.force:
            print(f"{f.stem}: уже есть, пропуск")
            continue
        llm.generate, rag.rewrite_query = original_generate, original_rewrite
        try:
            if args.reuse:
                old = json.loads((RUNS / args.reuse / f"{f.stem}.json").read_text(encoding="utf-8"))

                def generate(prompt, system, temperature=0.2, _old=old):
                    if system == FACTS_PROMPT:
                        usage = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "model": ""}
                        return {"text": _old["facts"], "usage": usage, "ms": 0}
                    return original_generate(prompt, system, temperature)

                llm.generate = generate
                rag.rewrite_query = lambda facts, _q=old["query"]: _q

            print(f"{f.stem}: прогон...", flush=True)
            if llm_client:
                llm_client.reset_calls()
            result = drafting.build_draft(f.read_text(encoding="utf-8-sig"), [])
            result["calls"] = llm_client.calls_snapshot() if llm_client else []
            result["meta"] = {
                "questionnaire": f.name,
                "date": datetime.now().isoformat(timespec="seconds"),
                "provider": info["provider"],
                "providerName": info["name"],
                "model": info["model"],
                "cloud": bool(info.get("cloud")),
                "collection": collection,
                "topK": config.DRAFT_TOP_K,
                "reusedFrom": args.reuse,
            }
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{f.stem}: готово за {result['timing']['totalMs'] / 1000:.0f} с")
        except Exception as e:  # одна упавшая анкета не должна останавливать прогон
            failed.append(f.stem)
            print(f"{f.stem}: ОШИБКА {type(e).__name__}: {e}")

    llm.generate, rag.rewrite_query = original_generate, original_rewrite
    if failed:
        sys.exit(f"Не обработаны: {', '.join(failed)}")


if __name__ == "__main__":
    main()

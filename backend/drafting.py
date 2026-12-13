"""Анкета → факты → поисковый запрос → фрагменты КР → черновик протокола (тезисы с цитатами)."""
import re
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from . import llm, rag, storage
from .config import DRAFT_TOP_K
from .prompts import DRAFT_PROMPT, FACTS_PROMPT, format_fragments


_BAD_DIR = Path(__file__).resolve().parents[1] / "logs" / "llm_bad_json"


def _dump_bad(text: str, draft: dict, attempt: int) -> None:
    """Сохранить ответ модели, который не разобрался как JSON, — чтобы потом увидеть, что пошло не так."""
    try:
        _BAD_DIR.mkdir(parents=True, exist_ok=True)
        u = draft.get("usage") or {}
        name = f"{datetime.now():%Y%m%d_%H%M%S}_try{attempt}.txt"
        head = (f"model: {u.get('model')}\nprompt_tokens: {u.get('promptTokens')}\n"
                f"completion_tokens: {u.get('completionTokens')}\nlength_chars: {len(text or '')}\n"
                f"{'-' * 60}\n")
        (_BAD_DIR / name).write_text(head + (text or "<пустой ответ>"), encoding="utf-8")
        print(f"   [draft] ответ не JSON, сохранён: logs/llm_bad_json/{name}")
    except Exception:
        pass


def _norm(s: str) -> str:
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[«»\"“”„'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:")


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    """Дословная цитата есть во фрагменте (с допуском на пробелы/кавычки/мелкие расхождения)."""
    q, t = _norm(quote), _norm(chunk_text)
    if len(q) < 8 or not t:
        return False
    if q in t:
        return True
    m = SequenceMatcher(None, t, q, autojunk=False).find_longest_match(0, len(t), 0, len(q))
    return m.size / len(q) >= 0.85


def verify_statement(st: dict, chunks_by_id: dict[str, dict]) -> str:
    """ok — все цитаты найдены в своих фрагментах; failed — нет цитат у рекомендации или цитата не найдена;
    pending — факт из анкеты (по КР не проверяется)."""
    cits = st.get("citations") or []
    if not cits:
        return "pending" if st.get("kind") == "fact" else "failed"
    for c in cits:
        ch = chunks_by_id.get(c["chunkId"])
        if not ch or not quote_in_chunk(c.get("quote", ""), ch["text"]):
            return "failed"
    return "ok"


def _to_statements(parsed: dict, chunks: list[dict]) -> list[dict]:
    by_rank = {c["rank"]: c for c in chunks}
    by_id = {c["chunkId"]: c for c in chunks}
    out = []
    for raw in parsed.get("statements") or []:
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        kind = "fact" if raw.get("kind") == "fact" else "recommendation"
        citations, bad_ref = [], False
        for src in raw.get("sources") or []:
            try:
                n = int(src.get("n"))
            except (TypeError, ValueError, AttributeError):
                bad_ref = True
                continue
            ch = by_rank.get(n)
            if not ch:
                bad_ref = True  # модель сослалась на несуществующий фрагмент
                continue
            citations.append({
                "chunkId": ch["chunkId"],
                "documentTitle": ch["documentTitle"],
                "page": ch["page"],
                "clause": ch.get("clause"),
                "quote": str(src.get("quote", "")).strip(),
                "score": ch["score"],
            })
        st = {
            "id": storage.new_id("st"),
            "section": str(raw.get("section", "")).strip() or None,
            "kind": kind,
            "text": text,
            "citations": citations,
        }
        st["verification"] = "failed" if bad_ref else verify_statement(st, by_id)
        out.append(st)
    return out


def _sum_usage(*usages: dict) -> dict:
    u = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0, "model": ""}
    models = []
    for x in usages:
        for k in ("promptTokens", "completionTokens", "totalTokens"):
            u[k] += int(x.get(k) or 0)
        if x.get("model") and x["model"] not in models:
            models.append(x["model"])
    u["model"] = ", ".join(models)
    return u


def build_draft(questionnaire: str, extras: list[str]) -> dict:
    """→ {"statements", "facts", "query", "chunks", "usage", "timing"}"""
    t0 = time.perf_counter()
    source = questionnaire
    if extras:
        source += "\n\nДОПОЛНИТЕЛЬНЫЕ МАТЕРИАЛЫ:\n" + "\n\n".join(extras)

    with llm.step("facts"):
        facts = llm.generate(source, FACTS_PROMPT, temperature=0.1)

    t_r = time.perf_counter()
    with llm.step("rewrite"):
        query = rag.rewrite_query(facts["text"])
    chunks = rag.search(query, DRAFT_TOP_K)
    retrieval_ms = int((time.perf_counter() - t_r) * 1000)

    prompt = f"ФАКТЫ ПАЦИЕНТА:\n{facts['text']}\n\nФРАГМЕНТЫ РЕКОМЕНДАЦИЙ:\n{format_fragments(chunks)}"
    with llm.step("draft"):
        draft = llm.generate(prompt, DRAFT_PROMPT, temperature=0.2)
    try:
        parsed = llm.parse_json_object(draft["text"])
    except ValueError:
        _dump_bad(draft["text"], draft, 1)
        # одна повторная попытка — модели иногда добавляют текст вокруг JSON
        with llm.step("draft_retry"):
            draft = llm.generate(prompt + "\n\nВерни ТОЛЬКО JSON-объект.", DRAFT_PROMPT, temperature=0.1)
        try:
            parsed = llm.parse_json_object(draft["text"])
        except ValueError:
            _dump_bad(draft["text"], draft, 2)
            raise

    t_v = time.perf_counter()
    statements = _to_statements(parsed, chunks)
    verification_ms = int((time.perf_counter() - t_v) * 1000)
    if not statements:
        raise ValueError("Модель не вернула ни одного тезиса")

    cited_ids = {c["chunkId"] for s in statements for c in s["citations"]}
    for c in chunks:
        c["cited"] = c["chunkId"] in cited_ids

    total_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "statements": statements,
        "facts": facts["text"],
        "query": query,
        "chunks": chunks,
        "usage": _sum_usage(facts["usage"], draft["usage"]),
        "timing": {
            "ttftMs": total_ms - verification_ms,
            "totalMs": total_ms,
            "retrievalMs": retrieval_ms,
            "generationMs": facts["ms"] + draft["ms"],
            "verificationMs": verification_ms,
        },
    }


def reverify_statement(session_id: str, statement_id: str) -> dict | None:
    statements = storage.get_draft(session_id)
    st = next((s for s in statements if s["id"] == statement_id), None)
    if not st:
        return None
    chunks = {}
    for m in storage.list_messages(session_id, "draft"):
        for c in m.get("chunkRefs") or []:
            chunks[c["chunkId"]] = c
    st["verification"] = verify_statement(st, chunks)
    storage.save_draft(session_id, statements)
    storage.touch_session(session_id)
    return st

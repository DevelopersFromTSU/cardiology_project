"""Анкета → один поисковый запрос, который пишет модель (RAG_QUERY_MODE=llm или анкета без клинических целей)."""
import time

try:
    from .llm_client import llm_generate
except ImportError:  # запуск как скрипта / импорт без пакета
    from llm_client import llm_generate


def rewrite_patient_query(patient_text: str, max_retries: int = 20) -> str:
    SYSTEM_REWRITE_INSTRUCTION = """
    Ты помогаешь искать по 10 клиническим рекомендациям РКО по кардиологии (АГ, ИБС, ОКС, ХСН, нарушения ритма
    и проводимости, дислипидемии). Перепиши жалобы и данные пациента в поисковый запрос медицинскими терминами.

    ПРАВИЛА:
    - Описывай то, что есть у пациента: симптомы, их характер, давность и динамику, условия возникновения,
      важные числа (АД, ЧСС, возраст), принимаемые препараты.
    - Если симптомы новые, нарастают, возникают в покое или длятся долго — добавь слова о неотложных состояниях
      и показаниях к госпитализации.
    - НЕ ставь диагноз и функциональный класс, НЕ добавляй шкалы и группы препаратов, которых нет в данных.
    - Не используй общие слова «клинические рекомендации», «РКО», «пациент», «протокол».

    ФОРМАТ: одна строка, 15–30 слов, без пояснений.
    """

    attempt = 1
    while attempt <= max_retries:
        try:
            print(f"🔄 [Rewriter] Попытка генерации поискового запроса через LLM ({attempt}/{max_retries})...")
            result = llm_generate(
                prompt=patient_text,
                system=SYSTEM_REWRITE_INSTRUCTION,
                temperature=0.1,
            )
            clean_query = " ".join(result.text.split())
            if clean_query:
                print(
                    f"✅ [Rewriter] Поисковый запрос сформирован ({result.model}, "
                    f"{result.total_tokens} tok, {result.total_ms} мс): {clean_query}"
                )
                return clean_query
            print("⚠️ [Rewriter] LLM вернула пустой ответ")
        except ValueError:
            raise  # нет ключа — повторять бессмысленно
        except Exception as e:
            # Сеть, лимиты (429), сбои сервера — уходим на повтор, БЕЗ возврата заглушек
            print(f"⚠️ [Rewriter] Ошибка при обращении к LLM (попытка {attempt}): {e}")

        time.sleep(5)
        attempt += 1

    # Если после всех попыток ответа нет — прерываем выполнение явной ошибкой, а не мусорной строкой
    raise RuntimeError(f"❌ Фатальный сбой: нейросеть не ответила после {max_retries} попыток.")

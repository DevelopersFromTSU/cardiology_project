import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { api, type ChatMessage, type ChatMode } from '@/api';
import { qk, useInvalidateSession } from './queries';
import { isAbortError } from '@/lib/utils';
import { useUi } from '@/store/ui';
import { ru } from '@/i18n/ru';

/**
 * Стриминг ответа по SSE. Держит локально: сообщение пользователя до подтверждения
 * сервером, растущий ответ ассистента и «осиротевшие» (прерванные/ошибочные) ответы,
 * чтобы «Стоп» оставлял полученный текст, даже если бэкенд его не сохранил.
 */
export function useChatStream(sessionId: string) {
  const qc = useQueryClient();
  const invalidate = useInvalidateSession();
  const ctrl = useRef<AbortController | null>(null);
  const [pendingUser, setPendingUser] = useState<ChatMessage | null>(null);
  const [streaming, setStreaming] = useState<ChatMessage | null>(null);
  const [orphans, setOrphans] = useState<ChatMessage[]>([]);

  useEffect(() => () => ctrl.current?.abort(), []);

  const send = useCallback(
    async (mode: ChatMode, content: string) => {
      if (ctrl.current) return;
      const controller = new AbortController();
      ctrl.current = controller;
      const now = new Date().toISOString();
      setPendingUser({
        id: `local-user-${now}`,
        sessionId,
        role: 'user',
        mode,
        content,
        createdAt: now,
        status: 'done',
      });
      let current: ChatMessage = {
        id: `local-asst-${now}`,
        sessionId,
        role: 'assistant',
        mode,
        content: '',
        createdAt: now,
        status: 'streaming',
      };
      const update = (patch: Partial<ChatMessage>) => {
        current = { ...current, ...patch };
        setStreaming(current);
      };
      update({});

      try {
        await api.chat(
          sessionId,
          { mode, content },
          (e) => {
            switch (e.type) {
              case 'start':
                update({ id: e.messageId });
                break;
              case 'delta':
                update({ content: current.content + e.text });
                break;
              case 'chunks':
                useUi.getState().selectChunk(null); // «Источники» переключаются на новый ответ
                update({ chunkRefs: e.chunks });
                break;
              case 'timing':
                update({ timing: e.timing });
                break;
              case 'usage':
                update({ usage: e.usage });
                break;
              case 'draft':
                qc.setQueryData(qk.draft(sessionId), e.statements);
                break;
              case 'error':
                update({ status: 'error', error: e.message });
                break;
              case 'done':
                update({ status: current.status === 'error' ? 'error' : 'done' });
                break;
            }
          },
          controller.signal,
        );
        if (current.status === 'error') setOrphans((o) => [...o, current]);
      } catch (e) {
        if (isAbortError(e)) {
          setOrphans((o) => [...o, { ...current, status: 'aborted' }]);
        } else {
          const msg = e instanceof Error ? e.message : ru.common.networkError;
          setOrphans((o) => [...o, { ...current, status: 'error', error: msg }]);
          toast.error(`${ru.chat.errorReply}: ${msg}`);
        }
      } finally {
        ctrl.current = null;
        await invalidate(sessionId);
        setStreaming(null);
        setPendingUser(null);
      }
    },
    [sessionId, qc, invalidate],
  );

  const stop = useCallback(() => ctrl.current?.abort(), []);

  return { send, stop, streaming, pendingUser, orphans, isStreaming: streaming !== null };
}

/** Склейка серверной ленты с локальными сообщениями без дублей (по id) */
export function mergeMessages(
  server: ChatMessage[],
  local: { pendingUser: ChatMessage | null; streaming: ChatMessage | null; orphans: ChatMessage[] },
  mode: ChatMode,
): ChatMessage[] {
  const out = [...server];
  const ids = new Set(server.map((m) => m.id));
  const push = (m: ChatMessage | null) => {
    if (!m || m.mode !== mode || ids.has(m.id)) return;
    ids.add(m.id);
    out.push(m);
  };
  // если сервер уже вернул ответ — значит, и вопрос пользователя у него есть
  const serverHasReply = !!local.streaming && server.some((m) => m.id === local.streaming!.id);
  const sid = local.streaming?.id;
  local.orphans.filter((o) => o.id !== sid).forEach(push);
  if (!serverHasReply) {
    push(local.pendingUser);
    push(local.orphans.find((o) => o.id === sid) ?? local.streaming);
  }
  return out;
}

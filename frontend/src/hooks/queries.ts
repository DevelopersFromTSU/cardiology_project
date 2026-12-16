import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { api } from '@/api';
import type {
  ChatMode,
  DraftStatement,
  ExportFormat,
  FeedbackInput,
  LlmProviderInput,
  LlmState,
  ReportFormat,
  ReportPart,
  Session,
  SessionListParams,
} from '@/api';
import { downloadBlob } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export const qk = {
  sessions: (p?: SessionListParams) => ['sessions', p ?? {}] as const,
  session: (id: string) => ['session', id] as const,
  messages: (id: string, mode?: ChatMode) => ['messages', id, mode ?? 'all'] as const,
  draft: (id: string) => ['draft', id] as const,
  llmCalls: (id: string) => ['llm-calls', id] as const,
  batch: (id: string) => ['batch', id] as const,
  llm: ['llm'] as const,
};

const isProcessing = (s?: Session) =>
  !!s && (s.status === 'processing' || s.files.some((f) => !['ready', 'error'].includes(f.status)));

export function useSessions(params: SessionListParams) {
  return useQuery({
    queryKey: qk.sessions(params),
    queryFn: () => api.listSessions(params),
    // новые анкеты от пациентов появляются без перезагрузки страницы
    refetchInterval: (q) => (q.state.data?.items.some(isProcessing) ? 1500 : 10_000),
  });
}

export function useSession(id: string | undefined) {
  return useQuery({
    queryKey: qk.session(id ?? ''),
    queryFn: () => api.getSession(id!),
    enabled: !!id,
    retry: (n, e) => !(e && 'status' in e && (e as { status: number }).status === 404) && n < 2,
    refetchInterval: (q) => (isProcessing(q.state.data) ? 1000 : false),
  });
}

export function useMessages(id: string | undefined, mode?: ChatMode) {
  return useQuery({
    queryKey: qk.messages(id ?? '', mode),
    queryFn: () => api.listMessages(id!, mode),
    enabled: !!id,
  });
}

export function useLlmCalls(id: string | undefined, enabled = true) {
  return useQuery({ queryKey: qk.llmCalls(id ?? ''), queryFn: () => api.getLlmCalls(id!), enabled: !!id && enabled });
}

export function useDraft(id: string | undefined) {
  return useQuery({ queryKey: qk.draft(id ?? ''), queryFn: () => api.getDraft(id!), enabled: !!id });
}

export function useBatch(id: string | undefined) {
  return useQuery({
    queryKey: qk.batch(id ?? ''),
    queryFn: () => api.getBatch(id!),
    enabled: !!id,
    refetchInterval: (q) =>
      q.state.data?.rows.some((r) => r.status === 'processing' || r.status === 'created') ? 1000 : false,
  });
}

/** Сброс всего, что зависит от сессии */
export function useInvalidateSession() {
  const qc = useQueryClient();
  return (id: string) =>
    Promise.all([
      qc.invalidateQueries({ queryKey: ['session', id] }),
      qc.invalidateQueries({ queryKey: ['messages', id] }),
      qc.invalidateQueries({ queryKey: ['draft', id] }),
      qc.invalidateQueries({ queryKey: ['llm-calls', id] }),
      qc.invalidateQueries({ queryKey: ['sessions'] }),
      qc.invalidateQueries({ queryKey: ['batch'] }),
    ]);
}

export function useRenameSession() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, title }: { id: string; title: string }) => api.renameSession(id, title),
    onSuccess: (s) => {
      qc.setQueryData(qk.session(s.id), s);
      void qc.invalidateQueries({ queryKey: ['sessions'] });
      toast.success(ru.sessions.renamed);
    },
  });
}

export function useDeleteSession() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteSession(id),
    onSuccess: (_d, id) => {
      qc.removeQueries({ queryKey: ['session', id] });
      void qc.invalidateQueries({ queryKey: ['sessions'] });
      toast.success(ru.sessions.deleted);
    },
  });
}

export function useRetryFile(sessionId: string) {
  const inv = useInvalidateSession();
  return useMutation({
    mutationFn: (fileId: string) => api.retryFile(sessionId, fileId),
    onSuccess: () => {
      void inv(sessionId);
      toast.info(ru.upload.retried);
    },
  });
}

function patchStatement(qc: ReturnType<typeof useQueryClient>, sessionId: string, st: DraftStatement) {
  qc.setQueryData<DraftStatement[]>(qk.draft(sessionId), (old) =>
    old?.map((x) => (x.id === st.id ? st : x)),
  );
}

export function useFeedback(sessionId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ statementId, input }: { statementId: string; input: FeedbackInput }) =>
      api.sendFeedback(sessionId, statementId, input),
    onSuccess: (st) => {
      patchStatement(qc, sessionId, st);
      void qc.invalidateQueries({ queryKey: ['session', sessionId] });
      void qc.invalidateQueries({ queryKey: ['sessions'] });
      void qc.invalidateQueries({ queryKey: ['batch'] });
      toast.success(ru.draft.feedbackSaved);
    },
  });
}

export function useVerifyStatement(sessionId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (statementId: string) => api.verifyStatement(sessionId, statementId),
    onSuccess: (st) => patchStatement(qc, sessionId, st),
  });
}

export function useVerifyMessage(sessionId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (messageId: string) => api.verifyMessage(messageId),
    onSuccess: (res, messageId) => {
      // обновляем сообщение на месте — без дублирования
      qc.setQueriesData<import('@/api').ChatMessage[]>({ queryKey: ['messages', sessionId] }, (old) =>
        old?.map((m) =>
          m.id === messageId ? { ...m, verification: res.verification, chunkRefs: res.chunkRefs } : m,
        ),
      );
    },
  });
}

export function useExport() {
  return useMutation({
    mutationFn: async (a: { kind: 'session' | 'batch'; id: string; format: ExportFormat; name: string }) => {
      const blob =
        a.kind === 'session' ? await api.exportSession(a.id, a.format) : await api.exportBatch(a.id, a.format);
      downloadBlob(blob, `${a.name}.${a.format}`);
    },
  });
}

export function useExportReport() {
  return useMutation({
    mutationFn: async (a: { id: string; parts: ReportPart[]; format: ReportFormat; name: string; label: string }) => {
      const blob = await api.exportReport(a.id, a.parts, a.format);
      downloadBlob(blob, `${a.name} — ${a.label}.${a.format}`);
    },
  });
}

/** Провайдеры и модели: общий для всего стенда выбор */
export function useLlm() {
  return useQuery({
    queryKey: qk.llm,
    queryFn: () => api.getLlm(),
    staleTime: 30_000,
  });
}

function useLlmMutation<V>(fn: (v: V) => Promise<LlmState>, okText?: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: (state) => {
      qc.setQueryData(qk.llm, state);
      if (okText) toast.success(okText);
    },
    onError: (e: Error) => toast.error(e.message || ru.common.networkError),
  });
}

export function useSetActiveLlm() {
  return useLlmMutation(({ providerId, model }: { providerId: string; model: string }) =>
    api.setActiveLlm(providerId, model),
  );
}

export function useSaveLlmProvider() {
  return useLlmMutation(
    ({ id, input }: { id?: string; input: LlmProviderInput }) =>
      id ? api.updateLlmProvider(id, input) : api.createLlmProvider(input),
    'Сохранено',
  );
}

export function useDeleteLlmProvider() {
  return useLlmMutation((id: string) => api.deleteLlmProvider(id), 'Провайдер удалён');
}

export function useTestLlm() {
  return useMutation({
    mutationFn: ({ id, model }: { id: string; model: string }) => api.testLlmProvider(id, model),
  });
}

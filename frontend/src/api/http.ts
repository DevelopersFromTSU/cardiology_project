import { HttpError, type ApiClient } from './transport';
import { readSse } from './sse';
import type {
  Batch,
  ChatMessage,
  DraftStatement,
  LlmCallsResult,
  LlmState,
  LlmTestResult,
  MessageVerifyResult,
  Paged,
  Session,
  SessionFile,
  SessionLogs,
} from './types';

const BASE = (import.meta.env.VITE_API_BASE ?? '/api').replace(/\/$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) throw new HttpError(res.status, await errorText(res));
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

async function requestBlob(path: string): Promise<Blob> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new HttpError(res.status, await errorText(res));
  return res.blob();
}

async function errorText(res: Response): Promise<string> {
  try {
    const j = (await res.json()) as { detail?: unknown; message?: unknown };
    const msg = j.detail ?? j.message;
    return typeof msg === 'string' ? msg : `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}

const json = (body: unknown, method = 'POST'): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

function filesForm(files: File[]): FormData {
  const fd = new FormData();
  files.forEach((f) => fd.append('files', f, f.name));
  return fd;
}

export const httpClient: ApiClient = {
  isMock: false,

  listSessions(params = {}) {
    const q = new URLSearchParams();
    if (params.q) q.set('q', params.q);
    if (params.status) q.set('status', params.status);
    if (params.from) q.set('from', params.from);
    q.set('page', String(params.page ?? 1));
    q.set('pageSize', String(params.pageSize ?? 200));
    return request<Paged<Session>>(`/sessions?${q}`);
  },
  createSession: (input = {}) => request<Session>('/sessions', json(input)),
  getSession: (id) => request<Session>(`/sessions/${id}`),
  renameSession: (id, title) => request<Session>(`/sessions/${id}`, json({ title }, 'PATCH')),
  deleteSession: (id) => request<void>(`/sessions/${id}`, { method: 'DELETE' }),

  uploadFiles: (sessionId, files) =>
    request<SessionFile[]>(`/sessions/${sessionId}/files`, { method: 'POST', body: filesForm(files) }),
  retryFile: (sessionId, fileId) =>
    request<SessionFile>(`/sessions/${sessionId}/files/${fileId}/retry`, { method: 'POST' }),

  createBatch: (files) =>
    request<{ batchId: string; sessions: Session[] }>('/batches', {
      method: 'POST',
      body: filesForm(files),
    }),
  getBatch: (id) => request<Batch>(`/batches/${id}`),

  listMessages: (sessionId, mode) =>
    request<ChatMessage[]>(`/sessions/${sessionId}/messages${mode ? `?mode=${mode}` : ''}`),

  async chat(sessionId, body, onEvent, signal) {
    const res = await fetch(`${BASE}/sessions/${sessionId}/chat`, {
      ...json(body),
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      signal,
    });
    if (!res.ok || !res.body) throw new HttpError(res.status, await errorText(res));
    await readSse(res.body, onEvent);
  },

  getDraft: (sessionId) => request<DraftStatement[]>(`/sessions/${sessionId}/draft`),
  getLlmCalls: (sessionId) => request<LlmCallsResult>(`/sessions/${sessionId}/llm-calls`),
  getLogs: (sessionId, after = 0) => request<SessionLogs>(`/sessions/${sessionId}/logs?after=${after}`),
  verifyStatement: (sessionId, sid) =>
    request<DraftStatement>(`/sessions/${sessionId}/statements/${sid}/verify`, { method: 'POST' }),
  verifyMessage: (messageId) =>
    request<MessageVerifyResult>(`/messages/${messageId}/verify`, { method: 'POST' }),
  sendFeedback: (sessionId, sid, input) =>
    request<DraftStatement>(`/sessions/${sessionId}/statements/${sid}/feedback`, json(input)),

  exportSession: (sessionId, format) => requestBlob(`/sessions/${sessionId}/export?format=${format}`),
  exportBatch: (batchId, format) => requestBlob(`/batches/${batchId}/export?format=${format}`),
  exportReport: (sessionId, parts, format) =>
    requestBlob(`/sessions/${sessionId}/report?parts=${parts.join(',')}&format=${format}`),

  getLlm: () => request<LlmState>('/llm'),
  createLlmProvider: (input) => request<LlmState>('/llm/providers', json(input)),
  updateLlmProvider: (id, input) => request<LlmState>(`/llm/providers/${id}`, json(input, 'PUT')),
  deleteLlmProvider: (id) => request<LlmState>(`/llm/providers/${id}`, { method: 'DELETE' }),
  setActiveLlm: (providerId, model) =>
    request<LlmState>('/llm/active', json({ providerId, model }, 'PUT')),
  testLlmProvider: (id, model) =>
    request<LlmTestResult>(`/llm/providers/${id}/test`, json({ model })),
};

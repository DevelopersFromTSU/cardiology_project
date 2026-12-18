import type {
  Batch,
  ChatMessage,
  ChatMode,
  ChatStreamEvent,
  DraftStatement,
  ExportFormat,
  FeedbackInput,
  LlmCallsResult,
  ReportFormat,
  ReportPart,
  LlmProviderInput,
  LlmState,
  LlmTestResult,
  MessageVerifyResult,
  SessionLogs,
  Paged,
  Session,
  SessionFile,
  SessionListParams,
} from './types';

/**
 * Единый контракт транспорта. Реальный клиент (http.ts) и мок (mock/client.ts)
 * реализуют его одинаково — компоненты не знают, с кем работают.
 * Если эндпоинты FastAPI отличаются, правится только http.ts.
 */
export interface ApiClient {
  readonly isMock: boolean;

  listSessions(params?: SessionListParams): Promise<Paged<Session>>;
  createSession(input?: { title?: string }): Promise<Session>;
  getSession(id: string): Promise<Session>;
  renameSession(id: string, title: string): Promise<Session>;
  deleteSession(id: string): Promise<void>;

  /** multipart; ответ — обновлённый список файлов сессии. Обработка стартует автоматически. */
  uploadFiles(sessionId: string, files: File[]): Promise<SessionFile[]>;
  /** Дополнение к контракту ТЗ: повтор обработки файла после ошибки разбора */
  retryFile(sessionId: string, fileId: string): Promise<SessionFile>;

  createBatch(files: File[]): Promise<{ batchId: string; sessions: Session[] }>;
  getBatch(id: string): Promise<Batch>;

  listMessages(sessionId: string, mode?: ChatMode): Promise<ChatMessage[]>;
  /** SSE-поток. Отмена — через signal (AbortController). */
  chat(
    sessionId: string,
    body: { mode: ChatMode; content: string },
    onEvent: (e: ChatStreamEvent) => void,
    signal: AbortSignal,
  ): Promise<void>;

  getDraft(sessionId: string): Promise<DraftStatement[]>;
  /** Полные запросы к модели по сессии: инструкция, сообщение, ответ */
  getLlmCalls(sessionId: string): Promise<LlmCallsResult>;
  /** Журнал обработки анкеты: строки с seq > after */
  getLogs(sessionId: string, after?: number): Promise<SessionLogs>;
  verifyStatement(sessionId: string, statementId: string): Promise<DraftStatement>;
  verifyMessage(messageId: string): Promise<MessageVerifyResult>;
  sendFeedback(sessionId: string, statementId: string, input: FeedbackInput): Promise<DraftStatement>;

  exportSession(sessionId: string, format: ExportFormat): Promise<Blob>;
  exportBatch(batchId: string, format: ExportFormat): Promise<Blob>;
  /** Отчёт по сессии: черновик, источники и цитаты, метрики, полные запросы к модели */
  exportReport(sessionId: string, parts: ReportPart[], format: ReportFormat): Promise<Blob>;

  /** Провайдеры и модели. Каждая правка возвращает обновлённое состояние целиком. */
  getLlm(): Promise<LlmState>;
  createLlmProvider(input: LlmProviderInput): Promise<LlmState>;
  updateLlmProvider(id: string, input: LlmProviderInput): Promise<LlmState>;
  deleteLlmProvider(id: string): Promise<LlmState>;
  setActiveLlm(providerId: string, model: string): Promise<LlmState>;
  /** Короткий тестовый запрос к модели (на сервере, отдельным процессом) */
  testLlmProvider(id: string, model?: string): Promise<LlmTestResult>;
}

export class HttpError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = 'HttpError';
  }
}

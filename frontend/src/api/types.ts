/**
 * Модель данных стенда. Отличия от исходного ТЗ (см. web/ТЗ.md, раздел «Правки»):
 *  - page: string — retriever.py отдаёт страницу строкой, иногда диапазоном «12-14»;
 *  - clause?: string — пункт рекомендаций пока не хранится в payload Qdrant;
 *  - StatementFeedback.verdict — отличает «Верно» от «ещё не размечено»;
 *  - ChatMessage.verification — результат «Перепроверить» у ответа.
 */

export type SessionStatus = 'created' | 'processing' | 'ready' | 'error';
export type ChatMode = 'draft' | 'qa';

/** Строка журнала обработки анкеты (GET /sessions/{id}/logs) */
export interface LogLine {
  seq: number;
  /** unix-время, секунды */
  ts: number;
  level: 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' | 'CRITICAL' | string;
  source: string;
  msg: string;
}
export interface SessionLogs {
  lines: LogLine[];
  /** seq последней строки — передать как after в следующем запросе */
  next: number;
}
export type ErrorTag =
  | 'hallucination'
  | 'wrong_citation'
  | 'missing'
  | 'irrelevant'
  | 'wording'
  | 'other';
export const ERROR_TAGS: readonly ErrorTag[] = [
  'hallucination',
  'wrong_citation',
  'missing',
  'irrelevant',
  'wording',
  'other',
];

export type FileStatus = 'pending' | 'uploading' | 'parsing' | 'generating' | 'ready' | 'error';
export type Verification = 'pending' | 'ok' | 'failed';
export type Role = 'doctor' | 'researcher';

export interface Session {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  status: SessionStatus;
  files: SessionFile[];
  stats?: SessionStats;
  batchId?: string;
}

export interface SessionFile {
  id: string;
  name: string;
  size: number;
  mime: string;
  status: FileStatus;
  error?: string;
  /** Время обработки файла (разбор + генерация), мс */
  processingMs?: number;
}

export interface SessionStats {
  tokensPrompt: number;
  tokensCompletion: number;
  tokensTotal: number;
  totalLatencyMs: number;
  statementsCount: number;
  errorsCount: number;
}

export interface ChatMessage {
  id: string;
  sessionId: string;
  role: 'user' | 'assistant' | 'system';
  mode: ChatMode;
  content: string;
  createdAt: string;
  status: 'streaming' | 'done' | 'error' | 'aborted';
  usage?: Usage;
  timing?: Timing;
  chunkRefs?: ChunkRef[];
  verification?: Verification;
  error?: string;
  /** у сообщения о черновике: чего в нём не хватает (нет разделов 6–8 и т.п.) */
  warning?: string | null;
  finishReason?: string;
}

export interface Usage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  model: string;
}

export interface Timing {
  ttftMs: number;
  totalMs: number;
  retrievalMs?: number;
  generationMs?: number;
  verificationMs?: number;
}

export interface ChunkRef {
  chunkId: string;
  documentTitle: string;
  page: string;
  clause?: string | null;
  /** 0..100 — проценты из reranker (logit → sigmoid) */
  score: number;
  rank: number;
  text: string;
  cited: boolean;
}

export interface DraftStatement {
  id: string;
  /** Раздел протокола: «Паспорт анамнеза», «Клиническая гипотеза и тактика», «Фокус очного приема» */
  section?: string | null;
  /** fact — факт из анкеты (по КР не проверяется), recommendation — опирается на КР */
  kind?: 'fact' | 'recommendation';
  text: string;
  citations: Citation[];
  verification: Verification;
  /** Сомнение кода, например «отрицает», хотя в анкете «нет данных» (backend/negations.py) */
  doubt?: string;
  feedback?: StatementFeedback;
}

export interface Citation {
  chunkId: string;
  documentTitle: string;
  page: string;
  clause?: string | null;
  quote: string;
  score: number;
}

export type FeedbackVerdict = 'correct' | 'error';

export interface StatementFeedback {
  statementId: string;
  verdict: FeedbackVerdict;
  /** Пусто при verdict = 'correct' */
  tags: ErrorTag[];
  comment?: string;
  createdAt: string;
}

export interface FeedbackInput {
  verdict: FeedbackVerdict;
  tags: ErrorTag[];
  comment?: string;
}

export interface SessionListParams {
  q?: string;
  status?: SessionStatus;
  /** ISO-дата, «созданы не раньше» */
  from?: string;
  page?: number;
  pageSize?: number;
}

export interface Paged<T> {
  items: T[];
  total: number;
  page: number;
  pageSize: number;
}

export interface BatchRow {
  sessionId: string;
  fileName: string;
  status: SessionStatus;
  statementsCount: number;
  errorsCount: number;
  tokensTotal: number;
  totalMs: number;
}

export interface Batch {
  id: string;
  createdAt: string;
  rows: BatchRow[];
}

export interface MessageVerifyResult {
  verification: Exclude<Verification, 'pending'>;
  chunkRefs: ChunkRef[];
}

export type ExportFormat = 'docx' | 'txt';

/** Части отчёта для анализа (режим «Исследователь») */
export type ReportPart = 'draft' | 'sources' | 'metrics' | 'llm';
export type ReportFormat = 'md' | 'json';

/** События SSE от POST /api/sessions/{id}/chat */
export type ChatStreamEvent =
  | { type: 'start'; messageId: string; mode: ChatMode }
  | { type: 'delta'; text: string }
  | { type: 'chunks'; chunks: ChunkRef[] }
  | { type: 'timing'; timing: Timing }
  | { type: 'usage'; usage: Usage }
  | { type: 'draft'; statements: DraftStatement[] }
  | { type: 'done'; messageId: string }
  | { type: 'error'; code: string; message: string };

export interface ApiError {
  status: number;
  message: string;
}

/** Провайдеры LLM и выбор модели (глобальный для стенда) */
export type LlmKind = 'yandex' | 'qwen' | 'gemini' | 'gigachat' | 'openai';

export interface LlmProvider {
  id: string;
  name: string;
  kind: LlmKind;
  /** true — запросы уходят за пределы нашей сети */
  cloud: boolean;
  baseUrl: string;
  folderId: string;
  scope: string;
  caBundle: string;
  verifySsl: boolean;
  models: string[];
  /** Сам ключ с сервера не приходит — только признак и последние символы */
  hasKey: boolean;
  keyHint: string;
}

export interface LlmActive {
  providerId: string;
  model: string;
}

export interface LlmState {
  active: LlmActive | null;
  providers: LlmProvider[];
}

export interface LlmProviderInput {
  name: string;
  kind: LlmKind;
  /** Пусто — ключ не менять */
  apiKey?: string;
  clearKey?: boolean;
  baseUrl: string;
  folderId: string;
  scope: string;
  caBundle: string;
  verifySsl: boolean;
  cloud: boolean;
  models: string[];
}

export interface LlmTestResult {
  ok: boolean;
  ms?: number;
  text?: string;
  error?: string;
  model?: string;
}

/** Шаг конвейера, на котором вызывалась модель */
export type LlmStep = 'facts' | 'rewrite' | 'draft' | 'draft_retry' | 'chat_draft' | 'chat_qa' | 'other';

/** Полный запрос к модели и её ответ (режим «Исследователь») */
export interface LlmCall {
  id: string;
  runId: string;
  /** «Черновик по анкете» или «Вопрос: …» */
  runLabel: string;
  step: LlmStep | string;
  ts: number;
  provider: string;
  model: string;
  temperature?: number | null;
  maxTokens?: number;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  ms: number;
  promptChars: number;
  answerChars: number;
  error?: string;
  /** stop — модель закончила сама, length — упёрлась в предел токенов */
  finishReason?: string;
  reasoningTokens?: number;
  /** тексты есть, только если на сервере LLM_LOG_PROMPTS не выключен */
  system?: string;
  prompt?: string;
  answer?: string;
}

export interface LlmCallsResult {
  enabled: boolean;
  items: LlmCall[];
}

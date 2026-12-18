/**
 * Мок-транспорт: та же поверхность, что у http-клиента. Данные живут в памяти
 * и дублируются в localStorage, чтобы переживать перезагрузку страницы.
 */
import { HttpError, type ApiClient } from '../transport';
import type {
  Batch,
  ChatMessage,
  ChatMode,
  ChunkRef,
  DraftStatement,
  ExportFormat,
  FeedbackInput,
  LlmProvider,
  LlmProviderInput,
  LlmState,
  Session,
  SessionFile,
  SessionStats,
  Timing,
  Usage,
} from '../types';
import { isAbortError, sleep, uid } from '@/lib/utils';
import { formatDate } from '@/lib/format';
import {
  answerFor,
  chunkById,
  DRAFT_TEMPLATES,
  templateFor,
  type AnswerSeed,
  type DraftTemplate,
} from '@/mocks/fixtures';
import { buildExport, type ExportReport } from './exportBuilder';

interface MockBatch {
  id: string;
  createdAt: string;
  sessionIds: string[];
}

interface DB {
  sessions: Session[];
  messages: ChatMessage[];
  drafts: Record<string, DraftStatement[]>;
  batches: MockBatch[];
  /** файлы, для которых нажали «Повторить» — при повторе ошибку не симулируем */
  retried: string[];
}

const STORAGE_KEY = 'cardio-pilot-mock-db-v1';
const MODEL = 'qwen3.5:9b (mock)';

const rnd = (min: number, max: number) => Math.round(min + Math.random() * (max - min));
const nowIso = () => new Date().toISOString();
const latency = () => sleep(rnd(120, 260));

// ---------- генерация данных ----------

function makeChunks(contextIds: string[], citedIds: string[]): ChunkRef[] {
  return contextIds.map((id, i) => ({
    ...chunkById(id),
    rank: i + 1,
    score: Math.max(18, 94 - i * 7 + rnd(-3, 3)),
    cited: citedIds.includes(id),
  }));
}

function quoteOf(text: string): string {
  return text.replace(/\s*\[демо-фрагмент\]\s*/, '').trim();
}

function buildDraft(tpl: DraftTemplate, chunks: ChunkRef[]): DraftStatement[] {
  return tpl.statements.map((st) => ({
    id: uid('st'),
    text: st.text,
    verification: st.verification,
    citations: st.cite.map((cid) => {
      const ch = chunks.find((c) => c.chunkId === cid) ?? { ...chunkById(cid), score: 70 };
      return {
        chunkId: cid,
        documentTitle: ch.documentTitle,
        page: ch.page,
        clause: ch.clause,
        quote: quoteOf(ch.text),
        score: ch.score,
      };
    }),
  }));
}

function makeUsage(completionWords: number, contextChunks: number): Usage {
  const promptTokens = 900 + contextChunks * rnd(180, 260);
  const completionTokens = Math.round(completionWords * 2.1) + rnd(5, 30);
  return { promptTokens, completionTokens, totalTokens: promptTokens + completionTokens, model: MODEL };
}

function makeTiming(totalMs: number, ttftMs: number): Timing {
  const retrievalMs = Math.round(ttftMs * 0.7);
  const verificationMs = rnd(250, 700);
  return {
    ttftMs,
    totalMs: totalMs + verificationMs,
    retrievalMs,
    generationMs: totalMs - retrievalMs,
    verificationMs,
  };
}

function cleanTitle(fileName: string): string {
  return fileName.replace(/\.(docx|pdf|txt|md)$/i, '');
}

// ---------- хранилище ----------

const emptyDb = (): DB => ({ sessions: [], messages: [], drafts: {}, batches: [], retried: [] });
let db: DB = emptyDb();
db = load();

function load(): DB {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw) as DB;
  } catch {
    /* localStorage недоступен — работаем в памяти */
  }
  return seed();
}

function save(): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(db));
  } catch {
    /* ignore */
  }
}

function findSession(id: string): Session {
  const s = db.sessions.find((x) => x.id === id);
  if (!s) throw new HttpError(404, 'Сессия не найдена');
  return s;
}

function computeStats(sessionId: string): SessionStats {
  const msgs = db.messages.filter((m) => m.sessionId === sessionId && m.usage);
  const draft = db.drafts[sessionId] ?? [];
  return {
    tokensPrompt: msgs.reduce((a, m) => a + (m.usage?.promptTokens ?? 0), 0),
    tokensCompletion: msgs.reduce((a, m) => a + (m.usage?.completionTokens ?? 0), 0),
    tokensTotal: msgs.reduce((a, m) => a + (m.usage?.totalTokens ?? 0), 0),
    totalLatencyMs: msgs.reduce((a, m) => a + (m.timing?.totalMs ?? 0), 0),
    statementsCount: draft.length,
    errorsCount: draft.filter((s) => s.feedback?.verdict === 'error').length,
  };
}

function withStats(s: Session): Session {
  return structuredClone({ ...s, stats: computeStats(s.id) });
}

function touch(s: Session): void {
  s.updatedAt = nowIso();
}

// ---------- симуляция обработки файлов ----------

const running = new Set<string>();

async function processSession(sessionId: string): Promise<void> {
  if (running.has(sessionId)) return;
  running.add(sessionId);
  try {
    for (;;) {
      const s = db.sessions.find((x) => x.id === sessionId);
      if (!s) return;
      const file = s.files.find((f) => f.status === 'pending');
      if (!file) break;
      const isQuestionnaire = s.files[0]?.id === file.id;
      const started = Date.now();
      const step = async (status: SessionFile['status'], ms: number) => {
        file.status = status;
        touch(s);
        save();
        await sleep(ms);
      };
      await step('uploading', rnd(250, 450));
      await step('parsing', rnd(600, 1000));
      const broken = /broken|ошибк/i.test(file.name) && !db.retried.includes(file.id);
      if (broken) {
        file.status = 'error';
        file.error = 'Не удалось извлечь текст: файл повреждён или защищён паролем.';
        file.processingMs = Date.now() - started;
        touch(s);
        save();
        continue;
      }
      if (isQuestionnaire) {
        await step('generating', rnd(1300, 2200));
        generateDraft(s, file.name);
      }
      file.status = 'ready';
      file.error = undefined;
      file.processingMs = Date.now() - started;
      touch(s);
      save();
    }
    const s = db.sessions.find((x) => x.id === sessionId);
    if (s) {
      const q = s.files[0];
      s.status = q && q.status === 'error' ? 'error' : 'ready';
      touch(s);
      save();
    }
  } finally {
    running.delete(sessionId);
  }
}

function generateDraft(s: Session, seed: string | DraftTemplate): void {
  const tpl = typeof seed === 'string' ? templateFor(seed) : seed;
  const cited = tpl.statements.flatMap((x) => x.cite);
  const chunks = makeChunks(tpl.context, cited);
  db.drafts[s.id] = buildDraft(tpl, chunks);
  const words = tpl.statements.reduce((a, x) => a + x.text.split(/\s+/).length, 0);
  const ttft = rnd(500, 900);
  db.messages.push({
    id: uid('msg'),
    sessionId: s.id,
    role: 'system',
    mode: 'draft',
    content: 'Анкета обработана, черновик готов',
    createdAt: nowIso(),
    status: 'done',
    usage: makeUsage(words, chunks.length),
    timing: makeTiming(ttft + words * rnd(28, 40), ttft),
    chunkRefs: chunks,
    verification: tpl.statements.every((x) => x.verification === 'ok') ? 'ok' : 'failed',
  });
}

function resumeUnfinished(): void {
  for (const s of db.sessions) {
    const unfinished = s.files.filter((f) => !['ready', 'error'].includes(f.status));
    if (unfinished.length) {
      unfinished.forEach((f) => (f.status = 'pending'));
      s.status = 'processing';
      void processSession(s.id);
    }
  }
}

// ---------- начальные данные ----------

function seed(): DB {
  db = emptyDb();
  const day = 24 * 3600 * 1000;
  const mk = (name: string, ageDays: number): Session => {
    const at = new Date(Date.now() - ageDays * day).toISOString();
    const s: Session = {
      id: uid('ses'),
      title: cleanTitle(name),
      createdAt: at,
      updatedAt: at,
      status: 'ready',
      files: [
        {
          id: uid('f'),
          name,
          size: rnd(30_000, 180_000),
          mime: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
          status: 'ready',
          processingMs: rnd(2500, 4200),
        },
      ],
    };
    db.sessions.push(s);
    return s;
  };

  const s1 = mk('Анкета_Ковалёв_А_Н.docx', 3);
  generateDraft(s1, DRAFT_TEMPLATES[0]);
  const d1 = db.drafts[s1.id];
  d1[0].feedback = { statementId: d1[0].id, verdict: 'correct', tags: [], createdAt: s1.createdAt };
  const last = d1[d1.length - 1];
  last.feedback = {
    statementId: last.id,
    verdict: 'error',
    tags: ['hallucination', 'irrelevant'],
    comment: 'В анкете нет показаний к коронарографии.',
    createdAt: s1.createdAt,
  };
  pushExchange(s1.id, 'draft', 'Какой целевой уровень АД для этого пациента?');
  pushExchange(s1.id, 'qa', 'Когда назначать антикоагулянты при фибрилляции предсердий?');

  const s2 = mk('Анкета_Белова_Н_Д.docx', 1);
  generateDraft(s2, DRAFT_TEMPLATES[1]);

  const s3 = mk('Анкета_Орлов_В_С_broken.pdf', 0);
  s3.status = 'error';
  s3.files[0].status = 'error';
  s3.files[0].mime = 'application/pdf';
  s3.files[0].error = 'Не удалось извлечь текст: файл повреждён или защищён паролем.';

  return db;
}

function pushExchange(sessionId: string, mode: ChatMode, question: string): void {
  db.messages.push({
    id: uid('msg'),
    sessionId,
    role: 'user',
    mode,
    content: question,
    createdAt: nowIso(),
    status: 'done',
  });
  const a = answerFor(question);
  const chunks = makeChunks(a.context, a.cited);
  const words = a.text.split(/\s+/).length;
  const ttft = rnd(450, 800);
  db.messages.push({
    id: uid('msg'),
    sessionId,
    role: 'assistant',
    mode,
    content: a.text,
    createdAt: nowIso(),
    status: 'done',
    usage: makeUsage(words, chunks.length),
    timing: makeTiming(ttft + words * 30, ttft),
    chunkRefs: chunks,
  });
}

// ---------- клиент ----------

/** Мок провайдеров: хранится только в памяти вкладки */
const llmDb: LlmState = {
  active: { providerId: 'local', model: 'qwen3.8-27b-q4km' },
  providers: [
    {
      id: 'local',
      name: 'Университетская (локальная)',
      kind: 'openai',
      cloud: false,
      baseUrl: 'http://10.0.0.5:8000/v1',
      folderId: '',
      scope: '',
      caBundle: '',
      verifySsl: true,
      models: ['qwen3.8-27b-q4km'],
      hasKey: false,
      keyHint: '',
    },
    {
      id: 'yandex',
      name: 'YandexGPT',
      kind: 'yandex',
      cloud: true,
      baseUrl: '',
      folderId: 'b1g…',
      scope: '',
      caBundle: '',
      verifySsl: true,
      models: ['yandexgpt-lite/latest'],
      hasKey: true,
      keyHint: '••••a1b2',
    },
  ],
};

function llmFromInput(id: string, input: LlmProviderInput, old?: LlmProvider): LlmProvider {
  const key = input.clearKey ? '' : (input.apiKey ?? '');
  return {
    id,
    name: input.name.trim(),
    kind: input.kind,
    cloud: input.kind === 'openai' ? input.cloud : true,
    baseUrl: input.baseUrl.trim(),
    folderId: input.folderId.trim(),
    scope: input.scope.trim(),
    caBundle: input.caBundle.trim(),
    verifySsl: input.verifySsl,
    models: [...new Set(input.models.map((x) => x.trim()).filter(Boolean))],
    hasKey: input.clearKey ? false : key ? true : (old?.hasKey ?? false),
    keyHint: input.clearKey ? '' : key ? '••••' + key.slice(-4) : (old?.keyHint ?? ''),
  };
}

function llmFixActive(): void {
  const a = llmDb.active;
  const p = a && llmDb.providers.find((x) => x.id === a.providerId);
  if (a && p?.models.includes(a.model)) return;
  const first = llmDb.providers.find((x) => x.models.length > 0);
  llmDb.active = first ? { providerId: first.id, model: first.models[0] } : null;
}

export const mockClient: ApiClient = {
  isMock: true,

  async listSessions(params = {}) {
    await latency();
    const q = params.q?.trim().toLowerCase();
    let items = db.sessions.filter((s) => {
      if (params.status && s.status !== params.status) return false;
      if (params.from && s.createdAt < params.from) return false;
      if (q) {
        const hay = [s.title, ...s.files.map((f) => f.name)].join(' ').toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    items = [...items].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
    const page = params.page ?? 1;
    const pageSize = params.pageSize ?? 200;
    return {
      items: items.slice((page - 1) * pageSize, page * pageSize).map(withStats),
      total: items.length,
      page,
      pageSize,
    };
  },

  async createSession(input = {}) {
    await latency();
    const at = nowIso();
    const s: Session = {
      id: uid('ses'),
      title: input.title?.trim() || `Сессия от ${formatDate(at)}`,
      createdAt: at,
      updatedAt: at,
      status: 'created',
      files: [],
    };
    db.sessions.push(s);
    save();
    return withStats(s);
  },

  async getSession(id) {
    await latency();
    return withStats(findSession(id));
  },

  async renameSession(id, title) {
    await latency();
    const s = findSession(id);
    s.title = title.trim() || s.title;
    touch(s);
    save();
    return withStats(s);
  },

  async deleteSession(id) {
    await latency();
    findSession(id);
    db.sessions = db.sessions.filter((s) => s.id !== id);
    db.messages = db.messages.filter((m) => m.sessionId !== id);
    delete db.drafts[id];
    save();
  },

  async uploadFiles(sessionId, files) {
    await latency();
    const s = findSession(sessionId);
    const hadFiles = s.files.length > 0;
    for (const f of files) {
      s.files.push({ id: uid('f'), name: f.name, size: f.size, mime: f.type, status: 'pending' });
    }
    if (!hadFiles && s.title.startsWith('Сессия от') && files[0]) s.title = cleanTitle(files[0].name);
    s.status = 'processing';
    touch(s);
    save();
    void processSession(s.id);
    return structuredClone(s.files);
  },

  async retryFile(sessionId, fileId) {
    await latency();
    const s = findSession(sessionId);
    const f = s.files.find((x) => x.id === fileId);
    if (!f) throw new HttpError(404, 'Файл не найден');
    db.retried.push(f.id);
    f.status = 'pending';
    f.error = undefined;
    s.status = 'processing';
    touch(s);
    save();
    void processSession(s.id);
    return structuredClone(f);
  },

  async createBatch(files) {
    await latency();
    const batch: MockBatch = { id: uid('batch'), createdAt: nowIso(), sessionIds: [] };
    const sessions: Session[] = files.map((f) => {
      const at = nowIso();
      const s: Session = {
        id: uid('ses'),
        title: cleanTitle(f.name),
        createdAt: at,
        updatedAt: at,
        status: 'processing',
        batchId: batch.id,
        files: [{ id: uid('f'), name: f.name, size: f.size, mime: f.type, status: 'pending' }],
      };
      db.sessions.push(s);
      batch.sessionIds.push(s.id);
      return s;
    });
    db.batches.push(batch);
    save();
    sessions.forEach((s, i) => setTimeout(() => void processSession(s.id), i * 350));
    return { batchId: batch.id, sessions: sessions.map(withStats) };
  },

  async getBatch(id) {
    await latency();
    const b = db.batches.find((x) => x.id === id);
    if (!b) throw new HttpError(404, 'Пакет не найден');
    const rows = b.sessionIds
      .map((sid) => db.sessions.find((s) => s.id === sid))
      .filter((s): s is Session => Boolean(s))
      .map((s) => {
        const st = computeStats(s.id);
        return {
          sessionId: s.id,
          fileName: s.files[0]?.name ?? s.title,
          status: s.status,
          statementsCount: st.statementsCount,
          errorsCount: st.errorsCount,
          tokensTotal: st.tokensTotal,
          totalMs: (s.files[0]?.processingMs ?? 0) || st.totalLatencyMs,
        };
      });
    const batch: Batch = { id: b.id, createdAt: b.createdAt, rows };
    return batch;
  },

  async listMessages(sessionId, mode) {
    await latency();
    findSession(sessionId);
    return structuredClone(
      db.messages.filter((m) => m.sessionId === sessionId && (!mode || m.mode === mode)),
    );
  },

  async chat(sessionId, body, onEvent, signal) {
    const s = findSession(sessionId);
    const started = Date.now();
    db.messages.push({
      id: uid('msg'),
      sessionId,
      role: 'user',
      mode: body.mode,
      content: body.content,
      createdAt: nowIso(),
      status: 'done',
    });
    touch(s);
    save();

    const seedAnswer: AnswerSeed = answerFor(body.content);
    const chunks = makeChunks(seedAnswer.context, seedAnswer.cited);
    const msg: ChatMessage = {
      id: uid('msg'),
      sessionId,
      role: 'assistant',
      mode: body.mode,
      content: '',
      createdAt: nowIso(),
      status: 'streaming',
      chunkRefs: chunks,
    };
    const finish = (status: ChatMessage['status']) => {
      msg.status = status;
      db.messages.push(msg);
      touch(s);
      save();
    };

    try {
      onEvent({ type: 'start', messageId: msg.id, mode: body.mode });
      await sleep(rnd(300, 600), signal);
      onEvent({ type: 'chunks', chunks });
      const ttft = Date.now() - started;
      const parts = seedAnswer.text.split(/(\s+)/);
      for (const p of parts) {
        if (!p) continue;
        msg.content += p;
        onEvent({ type: 'delta', text: p });
        if (p.trim()) await sleep(rnd(20, 40), signal);
      }
      const usage = makeUsage(parts.length / 2, chunks.length);
      const timing = makeTiming(Date.now() - started, ttft);
      msg.usage = usage;
      msg.timing = timing;
      onEvent({ type: 'timing', timing });
      onEvent({ type: 'usage', usage });
      if (body.mode === 'draft' && db.drafts[sessionId]) {
        onEvent({ type: 'draft', statements: structuredClone(db.drafts[sessionId]) });
      }
      finish('done');
      onEvent({ type: 'done', messageId: msg.id });
    } catch (e) {
      if (isAbortError(e)) {
        msg.timing = makeTiming(Date.now() - started, Date.now() - started);
        finish('aborted');
      }
      throw e;
    }
  },

  async getLogs(sessionId, after = 0) {
    await latency();
    findSession(sessionId);
    if (!(db.drafts[sessionId] ?? []).length) return { lines: [], next: after };
    const t = Date.now() / 1000 - 600;
    const msgs: [string, string][] = [
      ['INFO', '──── Обработка начата ────'],
      ['INFO', 'Файл «anketa.txt»: разбор текста'],
      ['INFO', 'Анкета прочитана (4312 символов). Модель: qwen3.8-27b (локально)'],
      ['INFO', 'Шаг 1/4. Извлечение фактов из анкеты — запрос к модели…'],
      ['INFO', 'Факты получены: 41.2 с, ответ 812 ток., окончание: stop'],
      ['INFO', 'Шаг 2/4. Поиск по клиническим рекомендациям: 6 целей'],
      ['INFO', '  [1/6] Жалобы: боль в груди — 4 фрагм., 62.0 с'],
      ['WARNING', 'Черновик неполный: нет разделов 7, 8 — повторный запрос'],
      ['INFO', 'Шаг 4/4. Проверка цитат: 24 тезиса, 19 цитат, не подтверждено тезисов: 1'],
      ['INFO', 'Готово: 24 тезиса, всего 9.8 мин'],
    ];
    const lines = msgs
      .map(([level, msg], i) => ({ seq: i + 1, ts: t + i * 50, level, source: 'pipeline', msg }))
      .filter((l) => l.seq > after);
    return { lines, next: lines.at(-1)?.seq ?? after };
  },

  async getLlmCalls(sessionId) {
    await latency();
    findSession(sessionId);
    const has = (db.drafts[sessionId] ?? []).length > 0;
    if (!has) return { enabled: true, items: [] };
    const base = { runId: 'run_demo', runLabel: 'Черновик по анкете', provider: 'local', model: 'qwen3.8-27b-q4km', ts: Date.now() / 1000 };
    const sys1 = 'Ты — медицинский дата-аналитик. Извлеки из текста анкеты пациента только достоверные факты…';
    const anketa = 'АНКЕТА ПАЦИЕНТА (заполнена самостоятельно)\n\nВОПРОС: Беспокоят ли вас давящие боли за грудиной?\nОТВЕТ: Да';
    const facts = '1. ПАСПОРТНЫЕ ДАННЫЕ: 58 лет, рост 176 см, вес 94 кг…';
    const frag = '[1] Ишемическая болезнь сердца 2024 РКО, стр. 47\nКурящим пациентам настоятельно рекомендуется отказ от курения…';
    const draftPrompt = `ФАКТЫ ПАЦИЕНТА:\n${facts}\n\nФРАГМЕНТЫ РЕКОМЕНДАЦИЙ:\n${frag}`;
    return {
      enabled: true,
      items: [
        { ...base, id: 'c1', step: 'facts', temperature: 0.1, maxTokens: 4096, promptTokens: 1320, completionTokens: 410, totalTokens: 1730, ms: 8200, promptChars: sys1.length + anketa.length, answerChars: facts.length, system: sys1, prompt: anketa, answer: facts },
        { ...base, id: 'c2', step: 'rewrite', temperature: 0.1, maxTokens: 4096, promptTokens: 900, completionTokens: 80, totalTokens: 980, ms: 3100, promptChars: 900, answerChars: 200, system: 'Ты — ведущий медицинский информатик…', prompt: facts, answer: 'стенокардия напряжения учащение приступов ОКС тропонин' },
        { ...base, id: 'c3', step: 'draft', temperature: 0.2, maxTokens: 4096, promptTokens: 9800, completionTokens: 2100, totalTokens: 11900, ms: 41000, promptChars: draftPrompt.length, answerChars: 1200, system: 'Ты — клинический эксперт-кардиолог…', prompt: draftPrompt, answer: '{"statements": […]}' },
      ],
    };
  },

  async getDraft(sessionId) {
    await latency();
    findSession(sessionId);
    return structuredClone(db.drafts[sessionId] ?? []);
  },

  async verifyStatement(sessionId, statementId) {
    await sleep(rnd(700, 1100));
    const st = (db.drafts[sessionId] ?? []).find((x) => x.id === statementId);
    if (!st) throw new HttpError(404, 'Тезис не найден');
    st.verification = st.citations.length > 0 ? 'ok' : 'failed';
    save();
    return structuredClone(st);
  },

  async verifyMessage(messageId) {
    await sleep(rnd(700, 1100));
    const m = db.messages.find((x) => x.id === messageId);
    if (!m) throw new HttpError(404, 'Сообщение не найдено');
    const refs = m.chunkRefs ?? [];
    const citedCount = refs.filter((r) => r.cited).length;
    const verification = citedCount >= 2 && m.status === 'done' ? 'ok' : 'failed';
    m.verification = verification;
    const s = db.sessions.find((x) => x.id === m.sessionId);
    if (s) touch(s);
    save();
    return { verification, chunkRefs: structuredClone(refs) };
  },

  async sendFeedback(sessionId, statementId, input: FeedbackInput) {
    await latency();
    if (input.verdict === 'error' && input.tags.length === 0) {
      throw new HttpError(422, 'Для ошибки нужен хотя бы один тег');
    }
    const st = (db.drafts[sessionId] ?? []).find((x) => x.id === statementId);
    if (!st) throw new HttpError(404, 'Тезис не найден');
    st.feedback = {
      statementId,
      verdict: input.verdict,
      tags: input.verdict === 'correct' ? [] : input.tags,
      comment: input.comment?.trim() || undefined,
      createdAt: nowIso(),
    };
    const s = db.sessions.find((x) => x.id === sessionId);
    if (s) touch(s);
    save();
    return structuredClone(st);
  },

  async exportSession(sessionId, format: ExportFormat) {
    await latency();
    const s = findSession(sessionId);
    return buildExport([report(s)], format);
  },

  async exportReport(sessionId, parts, format) {
    await latency();
    const s = findSession(sessionId);
    const body =
      format === 'json'
        ? JSON.stringify({ session: { id: s.id, title: s.title }, parts, mock: true }, null, 1)
        : `# Отчёт по сессии — ${s.title}\n\nДемо-режим: части ${parts.join(', ')}.\n`;
    return new Blob([body], { type: format === 'json' ? 'application/json' : 'text/markdown' });
  },

  async getLlm() {
    await latency();
    return structuredClone(llmDb);
  },

  async createLlmProvider(input) {
    await latency();
    if (!input.name.trim()) throw new HttpError(422, 'Укажите название провайдера');
    const id = llmDb.providers.some((p) => p.id === input.kind)
      ? `${input.kind}-${uid('p').slice(-4)}`
      : input.kind;
    llmDb.providers.push(llmFromInput(id, input));
    llmFixActive();
    return structuredClone(llmDb);
  },

  async updateLlmProvider(id, input) {
    await latency();
    const i = llmDb.providers.findIndex((p) => p.id === id);
    if (i < 0) throw new HttpError(404, 'Провайдер не найден');
    llmDb.providers[i] = llmFromInput(id, input, llmDb.providers[i]);
    llmFixActive();
    return structuredClone(llmDb);
  },

  async deleteLlmProvider(id) {
    await latency();
    llmDb.providers = llmDb.providers.filter((p) => p.id !== id);
    llmFixActive();
    return structuredClone(llmDb);
  },

  async setActiveLlm(providerId, model) {
    await latency();
    const p = llmDb.providers.find((x) => x.id === providerId);
    if (!p?.models.includes(model))
      throw new HttpError(422, 'Такой модели нет в списке провайдера');
    llmDb.active = { providerId, model };
    return structuredClone(llmDb);
  },

  async testLlmProvider(id, model) {
    await sleep(rnd(500, 1200));
    const p = llmDb.providers.find((x) => x.id === id);
    const name = model ?? p?.models[0] ?? '';
    if (!p) throw new HttpError(404, 'Провайдер не найден');
    if (/typo|опечат/i.test(name))
      return {
        ok: false,
        model: name,
        error: 'NotFoundError: model not found (мок)',
      };
    return { ok: true, model: name, ms: rnd(400, 1500), text: 'ок' };
  },

  async exportBatch(batchId, format: ExportFormat) {
    await latency();
    const b = db.batches.find((x) => x.id === batchId);
    if (!b) throw new HttpError(404, 'Пакет не найден');
    const reports = b.sessionIds
      .map((sid) => db.sessions.find((s) => s.id === sid))
      .filter((s): s is Session => Boolean(s))
      .map(report);
    return buildExport(reports, format);
  },
};

function report(s: Session): ExportReport {
  return {
    title: `Черновик протокола осмотра — ${s.title}`,
    date: formatDate(nowIso()),
    statements: db.drafts[s.id] ?? [],
  };
}

resumeUnfinished();
save();

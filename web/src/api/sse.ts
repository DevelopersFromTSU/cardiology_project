import type { ChatStreamEvent } from './types';

/**
 * Разбор SSE из тела ответа fetch (POST не поддерживается EventSource,
 * поэтому читаем ReadableStream вручную).
 */
export async function readSse(
  body: ReadableStream<Uint8Array>,
  onEvent: (e: ChatStreamEvent) => void,
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    let idx: number;
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const ev = parseBlock(raw);
      if (ev) onEvent(ev);
    }
  }
  const tail = parseBlock(buffer);
  if (tail) onEvent(tail);
}

function parseBlock(raw: string): ChatStreamEvent | null {
  let event = 'message';
  const dataLines: string[] = [];
  for (const line of raw.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^ /, ''));
  }
  if (dataLines.length === 0) return null;
  let data: unknown;
  try {
    data = JSON.parse(dataLines.join('\n'));
  } catch {
    return null;
  }
  return toEvent(event, data);
}

type Ev<T extends ChatStreamEvent['type']> = Extract<ChatStreamEvent, { type: T }>;

function toEvent(event: string, data: unknown): ChatStreamEvent | null {
  const d = (data ?? {}) as Record<string, unknown>;
  switch (event) {
    case 'start':
      return { type: 'start', messageId: String(d.messageId), mode: d.mode === 'qa' ? 'qa' : 'draft' };
    case 'delta':
      return { type: 'delta', text: String(d.text ?? '') };
    case 'chunks':
      return { type: 'chunks', chunks: (d.chunks ?? []) as Ev<'chunks'>['chunks'] };
    case 'timing':
      return { type: 'timing', timing: d as unknown as Ev<'timing'>['timing'] };
    case 'usage':
      return { type: 'usage', usage: d as unknown as Ev<'usage'>['usage'] };
    case 'draft':
      return { type: 'draft', statements: (d.statements ?? []) as Ev<'draft'>['statements'] };
    case 'done':
      return { type: 'done', messageId: String(d.messageId) };
    case 'error':
      return { type: 'error', code: String(d.code ?? 'error'), message: String(d.message ?? '') };
    default:
      return null;
  }
}

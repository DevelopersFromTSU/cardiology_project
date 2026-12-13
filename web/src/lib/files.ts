import { ru } from '@/i18n/ru';

export const MAX_FILE_MB = Number(import.meta.env.VITE_MAX_FILE_MB ?? 20) || 20;

const ALLOWED: Record<string, string[]> = {
  txt: ['text/plain'],
  md: ['text/markdown', 'text/x-markdown', 'text/plain'],
  docx: ['application/vnd.openxmlformats-officedocument.wordprocessingml.document'],
  pdf: ['application/pdf'],
};

export const ACCEPT = '.txt,.md,.docx,.pdf';

/** Возвращает текст ошибки или null, если файл подходит */
export function validateFile(f: File): string | null {
  const ext = f.name.split('.').pop()?.toLowerCase() ?? '';
  const mimes = ALLOWED[ext];
  if (!mimes) return ru.upload.badExt(f.name);
  // браузеры часто отдают пустой MIME для .md — тогда проверяем только расширение
  if (f.type && !mimes.includes(f.type)) return ru.upload.badMime(f.name);
  if (f.size > MAX_FILE_MB * 1024 * 1024) return ru.upload.tooBig(f.name, MAX_FILE_MB);
  return null;
}

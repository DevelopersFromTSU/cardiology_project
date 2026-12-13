const nf = new Intl.NumberFormat('ru-RU');

/** 1234 → «1 234» */
export function formatInt(n: number | undefined | null): string {
  if (n === undefined || n === null || Number.isNaN(n)) return '—';
  return nf.format(Math.round(n));
}

/** 2100 → «2,1 с»; 850 → «850 мс» */
export function formatMs(ms: number | undefined | null): string {
  if (ms === undefined || ms === null || Number.isNaN(ms)) return '—';
  if (ms < 1000) return `${Math.round(ms)} мс`;
  return `${(ms / 1000).toLocaleString('ru-RU', { maximumFractionDigits: 1 })} с`;
}

export function formatTokens(n: number | undefined | null): string {
  return n === undefined || n === null ? '—' : `${formatInt(n)} tok`;
}

/** Скор 0..100 (проценты из reranker) */
export function formatScore(score: number): string {
  return `${score.toLocaleString('ru-RU', { maximumFractionDigits: 1 })}%`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} КБ`;
  return `${(bytes / 1024 / 1024).toLocaleString('ru-RU', { maximumFractionDigits: 1 })} МБ`;
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString('ru-RU');
}

export function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString('ru-RU', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** Склонение: plural(3, ['чанк','чанка','чанков']) */
export function plural(n: number, forms: [string, string, string]): string {
  const a = Math.abs(n) % 100;
  const b = a % 10;
  if (a > 10 && a < 20) return forms[2];
  if (b > 1 && b < 5) return forms[1];
  if (b === 1) return forms[0];
  return forms[2];
}

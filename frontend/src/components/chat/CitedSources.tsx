import type { ChunkRef } from '@/api';
import { useUi } from '@/store/ui';
import { ru } from '@/i18n/ru';

/** Источники под ответом: ссылка [n] в тексте = фрагмент с rank n */
export function citedInOrder(chunks?: ChunkRef[]): ChunkRef[] {
  return (chunks ?? []).filter((c) => c.cited).sort((a, b) => a.rank - b.rank);
}

export function CitedSources({ chunks }: { chunks?: ChunkRef[] }) {
  const openChunk = useUi((s) => s.openChunk);
  const cited = citedInOrder(chunks);
  if (cited.length === 0) return null;
  return (
    <ol className="mt-3 space-y-1 border-t border-border pt-2">
      {cited.map((c) => (
        <li key={c.chunkId}>
          <button
            type="button"
            onClick={() => openChunk(c.chunkId)}
            className="min-h-11 w-full rounded-md px-2 py-1 text-left hover:bg-muted cursor-pointer"
          >
            <span className="font-semibold text-primary">[{c.rank}]</span> {c.documentTitle},{' '}
            {ru.common.page} {c.page}
            {c.clause ? `, ${ru.common.clause} ${c.clause}` : ''}
          </button>
        </li>
      ))}
    </ol>
  );
}

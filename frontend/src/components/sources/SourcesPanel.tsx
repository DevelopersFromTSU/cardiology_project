import { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Check } from 'lucide-react';
import type { ChatMessage, Session } from '@/api';
import { EmptyState } from '@/components/ui/empty-state';
import { SkeletonLines } from '@/components/ui/skeleton';
import { useMessages } from '@/hooks/queries';
import { useIsResearcher, useUi } from '@/store/ui';
import { formatDateTime, formatScore } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

/** Чанки последнего ответа; если выбран чанк из черновика/другого ответа — показываем тот ответ */
function pickMessage(msgs: ChatMessage[], chunkId: string | null): ChatMessage | undefined {
  const withChunks = msgs.filter((m) => m.chunkRefs?.length);
  if (chunkId) {
    const hit = [...withChunks].reverse().find((m) => m.chunkRefs!.some((c) => c.chunkId === chunkId));
    if (hit) return hit;
  }
  return withChunks.at(-1);
}

export function SourcesPanel({ session }: { session: Session }) {
  const { data, isLoading } = useMessages(session.id);
  const researcher = useIsResearcher();
  const selected = useUi((s) => s.selectedChunkId);
  const select = useUi((s) => s.selectChunk);
  const [onlyCited, setOnlyCited] = useState(false);
  const rowRefs = useRef<Record<string, HTMLTableRowElement | null>>({});

  const msg = useMemo(() => pickMessage(data ?? [], selected), [data, selected]);
  // врач видит только процитированные фрагменты (без чанков контекста и скоров)
  const showOnlyCited = !researcher || onlyCited;
  const rows = (msg?.chunkRefs ?? [])
    .filter((c) => !showOnlyCited || c.cited)
    .sort((a, b) => a.rank - b.rank);
  const current = rows.find((c) => c.chunkId === selected) ?? null;

  useEffect(() => {
    if (selected) rowRefs.current[selected]?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [selected, msg?.id]);

  if (isLoading) return <SkeletonLines lines={6} />;
  if (!msg) return <EmptyState icon={<BookOpen />} title={ru.sources.empty} hint={ru.sources.emptyHint} />;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="space-y-2 border-b border-border p-3">
        <h3 className="text-lg font-bold">{ru.sources.title}</h3>
        <p className="text-muted-foreground">
          {msg.role === 'system' ? 'Генерация черновика' : 'Ответ'} · {formatDateTime(msg.createdAt)}
        </p>
        {researcher && (
          <label className="flex min-h-11 items-center gap-3 cursor-pointer">
            <input
              type="checkbox"
              className="size-5"
              checked={onlyCited}
              onChange={(e) => setOnlyCited(e.target.checked)}
            />
            {ru.sources.onlyCited}
          </label>
        )}
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        <table className="w-full text-[0.95rem]">
          <thead className="sticky top-0 bg-muted">
            <tr>
              <th className="p-2 text-left">{ru.sources.rank}</th>
              <th className="p-2 text-left">{ru.sources.document}</th>
              <th className="p-2 text-left">{ru.sources.pageClause}</th>
              {researcher && <th className="p-2 text-right">{ru.sources.score}</th>}
              {researcher && (
                <th className="p-2 text-center" title={ru.sources.citedFull}>
                  {ru.sources.cited}
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {rows.map((c) => (
              <tr
                key={c.chunkId}
                ref={(el) => {
                  rowRefs.current[c.chunkId] = el;
                }}
                tabIndex={0}
                onClick={() => select(c.chunkId)}
                onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && select(c.chunkId)}
                aria-selected={c.chunkId === selected}
                className={cn(
                  'cursor-pointer border-b border-muted hover:bg-muted',
                  c.chunkId === selected && 'bg-warn-bg outline-2 outline-warn',
                )}
              >
                <td className="p-2 tabular-nums">{c.rank}</td>
                <td className="p-2">{c.documentTitle}</td>
                <td className="p-2">
                  {c.page}
                  {c.clause && (
                    <span className="line-clamp-3" title={c.clause}>
                      {ru.common.clause} {c.clause}
                    </span>
                  )}
                  {c.needsReview && <span className="block text-warn">{ru.common.needsReview}</span>}
                </td>
                {researcher && <td className="p-2 text-right tabular-nums">{formatScore(c.score)}</td>}
                {researcher && (
                  <td className="p-2 text-center">
                    {c.cited ? <Check className="mx-auto size-5 text-ok" aria-label={ru.common.yes} /> : <span className="sr-only">{ru.common.no}</span>}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="max-h-[40%] overflow-y-auto border-t-2 border-border bg-muted p-3">
        <h4 className="mb-1 font-semibold">{ru.sources.preview}</h4>
        {current ? (
          <>
            <p className="font-medium">
              {current.documentTitle}, {ru.common.page} {current.page}
              {current.clause ? `, ${ru.common.clause} ${current.clause}` : ''}
            </p>
            <p className="mt-1 whitespace-pre-wrap">{current.text}</p>
          </>
        ) : (
          <p className="text-muted-foreground">{ru.sources.choose}</p>
        )}
      </div>
    </div>
  );
}

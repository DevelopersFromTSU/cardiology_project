import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Undo2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { del, get, post, type Entry, type HistoryItem, type Saved } from './api';
import { useNeedAuthor, useSave, when } from './common';

const t = kb.book;
const show = (e: Entry | null) => e && (e.deleted ? '—' : (e.text ?? e.summary ?? (e.rows ? `${e.title ? `${e.title}\n` : ''}${e.rows.map((r) => r.join(' | ')).join('\n')}` : e.title) ?? e.comment ?? (e.bbox ? e.bbox.join(', ') : '')));

export function HistoryPanel({ book, onPage }: { book: string; onPage: (p: number) => void }) {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const { data } = useQuery({ queryKey: ['kb', 'history', book], queryFn: () => get<HistoryItem[]>(`/books/${book}/history`) });
  const orphans = useQuery({ queryKey: ['kb', 'orphans', book], queryFn: () => get<{ hash: string; text?: string; orig: string; author: string; page: number }[]>(`/books/${book}/orphans`) });
  const undo = useSave(({ id, author }: { id: string; author: string }) => post<Saved>(`/books/${book}/history/${id}/undo`, { author }), undefined, kb.undone);
  const drop = useMutation({ mutationFn: ({ h, author }: { h: string; author: string }) => del(`/books/${book}/orphans/${h}?author=${encodeURIComponent(author)}`), onSuccess: () => qc.invalidateQueries({ queryKey: ['kb'] }) });
  if (!data) return <SkeletonLines lines={6} />;
  return (
    <div className="space-y-3">
      {!!orphans.data?.length && (
        <div className="space-y-2 rounded-md border-2 border-warn bg-warn-bg p-2">
          <p className="font-medium text-warn-fg">{t.orphans}</p>
          {orphans.data.map((o) => (
            <div key={o.hash} className="rounded bg-background p-2 text-[0.9rem]">
              <p>{o.author}, {kb.page} {o.page}</p><p className="line-clamp-4 whitespace-pre-wrap">{o.text ?? '—'}</p>
              <Button size="sm" variant="ghost" onClick={() => need((author) => drop.mutate({ h: o.hash, author }))}>{t.drop}</Button>
            </div>
          ))}
        </div>
      )}
      {!data.length && <p>{t.noHistory}</p>}
      <ul className="space-y-2">
        {data.map((h) => {
          const was = show(h.before) ?? h.after?.orig;
          return (
            <li key={h.id} className="rounded-md border border-border p-2">
              <div className="flex items-start gap-2">
                <div className="flex-1">
                  <p className="font-medium">{h.target}: {h.action}</p>
                  <p className="text-[0.9rem] text-muted-foreground">{h.author}, {when(h.at)}{h.page && <>, <button type="button" className="cursor-pointer text-primary underline" onClick={() => onPage(h.page!)}>{kb.page} {h.page}</button></>}</p>
                </div>
                {h.kind && <Button size="icon" variant="ghost" aria-label={t.undo} title={t.undo} disabled={undo.isPending} onClick={() => need((author) => undo.mutate({ id: h.id, author }))}><Undo2 /></Button>}
              </div>
              {h.comment && <p>«{h.comment}»</p>}
              {(was || show(h.after)) && (
                <details className="text-[0.9rem]"><summary className="cursor-pointer text-primary">{t.was} / {t.became}</summary>
                  <p className="mt-1 max-h-48 overflow-auto rounded bg-err-bg p-2 whitespace-pre-wrap">{was || '—'}</p>
                  <p className="mt-1 max-h-48 overflow-auto rounded bg-ok-bg p-2 whitespace-pre-wrap">{show(h.after) || '—'}</p>
                </details>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

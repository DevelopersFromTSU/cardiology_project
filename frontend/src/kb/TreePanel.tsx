import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ChevronDown, ChevronRight, Pencil } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, put, type TreeNode } from './api';
import { useNeedAuthor, useSave } from './common';

const t = kb.book;

function Summary({ book, n, onDirty }: { book: string; n: TreeNode; onDirty: (d: boolean) => void }) {
  const [text, setText] = useState<string | null>(null);
  const need = useNeedAuthor();
  const dirty = text !== null && text !== (n.summary ?? '');
  useEffect(() => { onDirty(dirty); return () => onDirty(false); }, [dirty, onDirty]);
  const save = useSave((author: string) => put<Record<string, never>>(`/books/${book}/tree/${n.id}`, { author, text }), () => setText(null));
  if (text !== null)
    return (
      <div className="space-y-2">
        <Textarea aria-label={t.summary} className="min-h-32" value={text} onChange={(e) => setText(e.target.value)} />
        <div className="flex gap-2"><Button size="sm" disabled={save.isPending} onClick={() => need((a) => save.mutate(a))}>{kb.save}</Button><Button size="sm" variant="ghost" onClick={() => setText(null)}>{kb.cancel}</Button></div>
      </div>
    );
  return <p>{n.summary ?? t.noSummary} <button type="button" className="inline-flex cursor-pointer align-middle text-primary" aria-label={t.editSummary} title={t.editSummary} onClick={() => setText(n.summary ?? '')}><Pencil className="size-4" /></button></p>;
}

export function TreePanel({ book, page, onPage, dirty, onDirty }: { book: string; page: number; onPage: (p: number) => void; dirty: boolean; onDirty: (d: boolean) => void }) {
  const { data } = useQuery({ queryKey: ['kb', 'tree', book], queryFn: () => get<TreeNode[]>(`/books/${book}/tree`) });
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [sel, setSel] = useState<string | null>(null);
  const by = useMemo(() => new Map(data?.map((n) => [n.id, n])), [data]);
  const review = useMemo(() => {
    const sum = (n: TreeNode): number => n.needsReview + n.children.map((c) => by.get(c)!).filter((c) => c.kind === 'heading').reduce((a, c) => a + sum(c), 0);
    return new Map(data?.map((n) => [n.id, sum(n)]));
  }, [data, by]);
  if (!data) return <SkeletonLines lines={10} />;
  const leave = () => !dirty || window.confirm(kb.unsaved);   // резюме в правке: уход с раздела сотрёт текст
  const row = (n: TreeNode) => {
    const shown = open[n.id] ?? false;
    const here = !!n.pages && n.pages[0] <= page && page <= n.pages[1];
    return (
      <li key={n.id}>
        <div className={cn('flex items-start rounded-md', here && 'bg-accent')}>
          {n.children.length ? (
            <button type="button" className="mt-1.5 cursor-pointer rounded p-0.5 hover:bg-slate-200" aria-label={n.title} aria-expanded={shown} onClick={() => (!shown || leave()) && setOpen({ ...open, [n.id]: !shown })}>{shown ? <ChevronDown className="size-5" /> : <ChevronRight className="size-5" />}</button>
          ) : <span className="w-6 shrink-0" />}
          <button type="button" className={cn('flex-1 cursor-pointer rounded px-1 py-1.5 text-left leading-snug hover:underline', n.kind === 'part' && 'text-muted-foreground')} onClick={() => { if (!leave()) return; setSel(sel === n.id ? null : n.id); if (n.pages && !here) onPage(n.pages[0]); }}>
            {n.kind === 'part' ? n.title.split(' — ').pop() : n.title}
            {n.pages && <span className="text-[0.85rem] text-muted-foreground"> {kb.page} {n.pages[0]}{n.pages[1] !== n.pages[0] && `–${n.pages[1]}`}</span>}
          </button>
          {!!review.get(n.id) && <Badge variant="warn" className="mt-1.5 mr-1" title={kb.chunk.needsReview}>{review.get(n.id)}</Badge>}
        </div>
        {sel === n.id && <div className="my-1 ml-6 rounded-md border border-border bg-muted p-2 text-[0.95rem]"><Summary key={n.summary} book={book} n={n} onDirty={onDirty} /></div>}
        {shown && <ul className="ml-4 border-l border-border pl-1">{n.children.map((c) => row(by.get(c)!))}</ul>}
      </li>
    );
  };
  return <ul>{data.filter((n) => !n.parent).map(row)}</ul>;
}

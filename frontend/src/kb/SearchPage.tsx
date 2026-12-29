import { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Search } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input, Select } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { get, type Book, type Hit } from './api';
import { Field } from './common';

const t = kb.search;
export const openHit = (h: Hit) => `/kb/books/${h.book}?page=${h.page}&chunk=${h.id}`;

export function HitCard({ h, n, children }: { h: Hit; n: number; children?: React.ReactNode }) {
  return (
    <li className="rounded-lg border-2 border-border p-3">
      <p className="flex flex-wrap items-center gap-2 text-[0.95rem]">
        <span className="font-bold">{n}</span>
        <span className="font-semibold">{h.bookTitle}</span>
        <span className="text-muted-foreground">{h.path.split(' › ').pop()}, {kb.page} {h.page}, {h.id}{h.object && ` (${h.object})`}</span>
        {h.needsReview && <Badge variant="warn">{kb.chunk.needsReview}</Badge>}
        {h.score !== null && <Badge>{h.score}</Badge>}
        <Link className="ml-auto text-primary underline" to={openHit(h)} target="_blank" rel="noopener">{t.open}</Link>
      </p>
      <p className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap">{h.text}</p>
      {children}
    </li>
  );
}

export function SearchPage() {
  const [p, setP] = useSearchParams();
  const [q, setQ] = useState(p.get('q') ?? '');
  const variant = p.get('variant') ?? 'hybrid_rerank';
  const book = p.get('book') ?? '';
  const asked = p.get('q') ?? '';
  const books = useQuery({ queryKey: ['kb', 'books'], queryFn: () => get<Book[]>('/books') });
  const names = useQuery({ queryKey: ['kb', 'metrics'], queryFn: () => get<{ variants: Record<string, string> }>('/metrics') });
  const res = useQuery({ queryKey: ['kb', 'search', asked, variant, book], enabled: asked.length > 2, retry: false, queryFn: () => get<{ items: Hit[]; sections: { id: string; bookTitle: string; path: string }[] }>(`/search?${new URLSearchParams({ q: asked, variant, ...(book && { book }) })}`) });
  const set = (x: Record<string, string>) => setP({ q: asked, variant, book, ...x });
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-4 p-4 md:p-6">
        <h1 className="text-2xl font-bold">{t.title}</h1>
        <form className="grid items-end gap-3 md:grid-cols-[minmax(0,1fr)_auto]" onSubmit={(e) => { e.preventDefault(); set({ q: q.trim() }); }}>
          <Field label={t.ask}><Input value={q} onChange={(e) => setQ(e.target.value)} /></Field>
          <Button type="submit" disabled={q.trim().length < 3}><Search />{t.go}</Button>
        </form>
        <div className="grid gap-3 md:grid-cols-2">
          <Field label={t.variant}><Select value={variant} onChange={(e) => set({ variant: e.target.value })}>{Object.entries(names.data?.variants ?? {}).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</Select></Field>
          <Field label={t.book}><Select value={book} onChange={(e) => set({ book: e.target.value })}><option value="">{t.all}</option>{books.data?.map((b) => <option key={b.id} value={b.id}>{b.title}</option>)}</Select></Field>
        </div>
        {res.isFetching && <SkeletonLines lines={6} />}
        {!res.isFetching && res.data && (
          <>
            {!!res.data.sections.length && <div className="rounded-md bg-muted p-3"><p className="font-semibold">{t.sections}</p><ul className="list-disc pl-5">{res.data.sections.map((s) => <li key={s.bookTitle + s.id}>{s.bookTitle}: {s.path}</li>)}</ul></div>}
            {res.data.items.length ? <ol className="space-y-3">{res.data.items.map((h, i) => <HitCard key={h.key} h={h} n={i + 1} />)}</ol> : <p>{t.nothing}</p>}
          </>
        )}
      </div>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useState } from 'react';
import { useParams, useSearchParams } from 'react-router-dom';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { ChevronLeft, ChevronRight, ImagePlus, Table2 } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, post, url, type BookInfo, type Box, type PageData, type Saved } from './api';
import { BoxCanvas, type Shape } from './BoxCanvas';
import { ChunkList, ChunkRow } from './ChunkList';
import { ChunkPanel } from './ChunkPanel';
import { HistoryPanel } from './HistoryPanel';
import { ObjectPanel } from './ObjectPanel';
import { TreePanel } from './TreePanel';
import { useDirtyGuard, useNeedAuthor, useSave } from './common';

const t = kb.book;
const COLORS = { heading: '#7c3aed', table: '#15803d', figure: '#c2410c', lost: '#b91c1c', review: '#d97706' };
const TEXT = ['#1d4ed8', '#0891b2'];     // соседние чанки — разными синими, чтобы была видна граница

export interface Sel { kind: 'chunk' | 'object'; id: string }

export function BookPage() {
  const id = useParams().id!;
  const [params, setParams] = useSearchParams();
  const page = Math.max(1, Number(params.get('page')) || 1);
  const tab = params.get('tab') ?? 'tree';
  const sel = useMemo<Sel | null>(() => (params.get('chunk') ? { kind: 'chunk', id: params.get('chunk')! } : params.get('object') ? { kind: 'object', id: params.get('object')! } : null), [params]);
  const [view, setView] = useState<'marked' | 'original' | 'both'>('marked');
  const [draw, setDraw] = useState<'table' | 'figure' | null>(null);
  const [box, setBox] = useState<Box | null>(null);          // новая рамка выбранной области, ещё не сохранённая
  const [moving, setMoving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [sumDirty, setSumDirty] = useState(false);            // резюме раздела в левой панели, теряется при смене вкладки
  const need = useNeedAuthor();
  useDirtyGuard(dirty || !!box || sumDirty);

  const book = useQuery({ queryKey: ['kb', 'book', id], queryFn: () => get<BookInfo>(`/books/${id}`) });
  const { data, isLoading } = useQuery({ queryKey: ['kb', 'page', id, page], queryFn: () => get<PageData>(`/books/${id}/pages/${page}`), placeholderData: keepPreviousData });

  const go = useCallback((next: Record<string, string | null>, force = false) => {
    if (!force && (dirty || box || (sumDirty && 'tab' in next)) && !window.confirm(kb.unsaved)) return;
    setDirty(false); setBox(null); setMoving(false);
    setParams((p) => {
      const q = new URLSearchParams(p);
      Object.entries(next).forEach(([k, v]) => (v === null ? q.delete(k) : q.set(k, v)));
      return q;
    }, { replace: 'tab' in next && Object.keys(next).length === 1 });
  }, [dirty, box, sumDirty, setParams]);
  const select = useCallback((s: Sel | null, p?: number, force = false) =>
    go({ chunk: s?.kind === 'chunk' ? s.id : null, object: s?.kind === 'object' ? s.id : null, ...(p ? { page: String(p) } : {}) }, force), [go]);

  const add = useSave(({ author, type, bbox }: { author: string; type: string; bbox: Box }) => post<Saved>(`/books/${id}/objects`, { author, type, page, bbox }),
    (r) => { if (r.object) select({ kind: 'object', id: r.object.id }, undefined, true); });

  const pages = data?.pages ?? book.data?.pages ?? 1;
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.closest('input,textarea,select,svg,[role=dialog]')) return;
      if (e.key === 'ArrowLeft' && page > 1) go({ page: String(page - 1), chunk: null, object: null });
      if (e.key === 'ArrowRight' && page < pages) go({ page: String(page + 1), chunk: null, object: null });
    };
    window.addEventListener('keydown', f);
    return () => window.removeEventListener('keydown', f);
  }, [page, pages, go]);

  const shapes = useMemo<Shape[]>(() => {
    if (!data || data.page !== page) return [];
    const out: Shape[] = [];
    let n = 0;
    data.chunks.filter((c) => c.type === 'text').forEach((c) => {
      const color = c.needsReview ? COLORS.review : TEXT[n++ % 2];
      c.boxes.forEach((b) => out.push({ id: `chunk:${c.id}`, box: b, color, fill: 0.12, title: `${c.id}: ${c.text.slice(0, 120)}` }));
    });
    data.items.forEach((o) => o.boxes.forEach((b, i) => {
      if (o.kind === 'heading') out.push({ id: `heading:${o.id}`, box: b, color: COLORS.heading, fill: 0.15, title: o.title });
      else {
        const active = sel?.kind === 'object' && sel.id === o.id;
        out.push({ id: `object:${o.id}`, box: active && box && i === 0 ? box : b, color: data.chunks.some((c) => c.object === o.id && c.needsReview) ? COLORS.review : COLORS[o.kind], fill: 0.06, label: i === 0 ? o.id : undefined, title: o.title, editable: active && moving && i === 0 });
      }
    }));
    data.lost.forEach((l, i) => out.push({ id: `lost:${i}`, box: l.box, color: COLORS.lost, dashed: true, fill: 0.2, title: `${t.lost}: ${l.text}` }));
    return out;
  }, [data, page, sel, box, moving]);
  const canvasSel = sel ? (sel.kind === 'object' ? `object:${sel.id}` : data?.chunks.find((c) => c.id === sel.id)?.object ? `object:${data.chunks.find((c) => c.id === sel.id)!.object}` : `chunk:${sel.id}`) : null;
  const src = url(`/books/${id}/pages/${page}/image`);
  const pageAlt = `${book.data?.title ?? ''}, ${kb.page} ${page}`;

  const canvas = data && data.page === page && (
    <BoxCanvas
      src={src} size={data.size} alt={pageAlt} className="shadow-md" shapes={shapes} selected={canvasSel} drawing={!!draw} onCancelDraw={() => setDraw(null)}
      onSelect={(k) => {
        if (moving) return;
        const [kind, x] = k?.split(':') ?? [];
        if (kind === 'chunk' || kind === 'object') { if (k !== canvasSel) select({ kind, id: x }); }
        else if (!k && sel) select(null);
      }}
      onChange={(_, b) => setBox(b)}
      onDraw={(bbox) => { const type = draw!; setDraw(null); need((author) => add.mutate({ author, type, bbox })); }}
    />
  );

  return (
    <div className="grid h-full grid-cols-1 overflow-y-auto max-lg:auto-rows-max lg:grid-cols-[minmax(260px,22rem)_minmax(0,1fr)_minmax(300px,30rem)] lg:overflow-hidden">
      <aside className="flex min-h-0 flex-col border-b-2 border-border lg:border-r-2 lg:border-b-0">
        <h1 className="px-3 pt-3 text-lg leading-snug font-bold">{book.data?.title ?? kb.loading}</h1>
        <Tabs value={tab} onValueChange={(v) => go({ tab: v })} className="flex min-h-0 flex-1 flex-col p-3">
          <TabsList className="self-start">
            <TabsTrigger value="tree">{t.tree}</TabsTrigger>
            <TabsTrigger value="chunks">{t.chunks}</TabsTrigger>
            <TabsTrigger value="history">{t.history}</TabsTrigger>
          </TabsList>
          <TabsContent value="tree" className="min-h-0 flex-1 overflow-y-auto pt-2 max-lg:max-h-80"><TreePanel book={id} page={page} onPage={(p) => go({ page: String(p), chunk: null, object: null })} dirty={sumDirty} onDirty={setSumDirty} /></TabsContent>
          <TabsContent value="chunks" className="flex min-h-0 flex-1 flex-col pt-2 max-lg:max-h-96">
            <ChunkList book={id} reasons={book.data?.reasons ?? []} selected={sel?.kind === 'chunk' ? sel.id : null} initial={params.get('only') ?? ''} onOpen={(c) => select({ kind: 'chunk', id: c.id }, c.page)} />
          </TabsContent>
          <TabsContent value="history" className="min-h-0 flex-1 overflow-y-auto pt-2 max-lg:max-h-96"><HistoryPanel book={id} onPage={(p) => go({ page: String(p), chunk: null, object: null })} /></TabsContent>
        </Tabs>
      </aside>

      <main className="flex min-h-0 min-w-0 flex-col bg-slate-200">
        <div className="flex flex-wrap items-center gap-2 border-b border-border bg-background px-3 py-2">
          <Button size="icon" variant="outline" aria-label={t.prev} title={t.prev} disabled={page <= 1} onClick={() => go({ page: String(page - 1), chunk: null, object: null })}><ChevronLeft /></Button>
          <form key={page} onSubmit={(e) => {
            e.preventDefault();
            const n = Number(new FormData(e.currentTarget).get('p'));
            if (n >= 1 && n <= pages) go({ page: String(n), chunk: null, object: null });
          }} className="flex items-center gap-2">
            <Input name="p" aria-label={kb.page} inputMode="numeric" defaultValue={page} className="w-20 text-center" />
            <span className="whitespace-nowrap">{t.of} {pages}</span>
          </form>
          <Button size="icon" variant="outline" aria-label={t.next} title={t.next} disabled={page >= pages} onClick={() => go({ page: String(page + 1), chunk: null, object: null })}><ChevronRight /></Button>
          <div role="radiogroup" aria-label={t.marked} className="ml-auto inline-flex gap-1 rounded-lg bg-muted p-1">
            {(['marked', 'original', 'both'] as const).map((v) => (
              <button key={v} type="button" role="radio" aria-checked={view === v} onClick={() => setView(v)} className={cn('min-h-10 cursor-pointer rounded-md px-3 font-medium', view === v ? 'bg-background text-primary shadow' : 'hover:bg-slate-200')}>{t[v]}</button>
            ))}
          </div>
          <Button variant="outline" size="icon" aria-label={t.addTable} title={t.addTable} disabled={!data || data.skipped || add.isPending} onClick={() => { setView('marked'); setDraw('table'); }}><Table2 /></Button>
          <Button variant="outline" size="icon" aria-label={t.addFigure} title={t.addFigure} disabled={!data || data.skipped || add.isPending} onClick={() => { setView('marked'); setDraw('figure'); }}><ImagePlus /></Button>
        </div>
        {draw && <p role="status" className="bg-accent px-3 py-2 font-medium text-accent-foreground">{t.drawHint}</p>}
        {add.isPending && <p role="status" className="bg-accent px-3 py-2 font-medium text-accent-foreground">{kb.loading}</p>}
        {data?.skipped && <p className="bg-warn-bg px-3 py-2 text-warn-fg">{t.skipped}</p>}
        <div className="min-h-0 flex-1 overflow-auto p-3">
          {isLoading ? <SkeletonLines lines={12} /> : (
            <div className={cn('mx-auto', view === 'both' ? 'grid max-w-[110rem] grid-cols-2 gap-3' : 'max-w-4xl')}>
              {view !== 'marked' && <img src={src} alt={pageAlt} className="block w-full bg-white shadow-md" />}
              {view !== 'original' && canvas}
            </div>
          )}
        </div>
        {view !== 'original' && (
          <ul className="flex flex-wrap gap-x-4 gap-y-1 border-t border-border bg-background px-3 py-2 text-[0.9rem]">
            {([['heading', COLORS.heading], ['text', TEXT[0]], ['table', COLORS.table], ['figure', COLORS.figure], ['review', COLORS.review], ['lost', COLORS.lost]] as const).map(([k, c]) => (
              <li key={k} className="flex items-center gap-1.5"><span className="size-3.5 rounded-sm border-2" style={{ borderColor: c, background: `${c}33` }} />{t.legend[k]}</li>
            ))}
          </ul>
        )}
      </main>

      <aside className="min-h-0 overflow-y-auto border-t-2 border-border p-3 lg:border-t-0 lg:border-l-2">
        {sel?.kind === 'chunk' ? (
          <ChunkPanel key={sel.id} book={id} id={sel.id} onDirty={setDirty} onBack={() => select(null)} onObject={(o) => select({ kind: 'object', id: o })}
            onMoved={(c) => select(c ? { kind: 'chunk', id: c.id } : null, undefined, true)} />
        ) : sel?.kind === 'object' ? (
          <ObjectPanel key={sel.id} book={id} id={sel.id} page={page} box={box} moving={moving} onMoving={(m) => { setMoving(m); setBox(null); setView('marked'); }} onDirty={setDirty} onBack={() => select(null)}
            onChunk={(c) => select({ kind: 'chunk', id: c })} onMoved={(o) => select(o ? { kind: 'object', id: o.id } : null, undefined, true)} />
        ) : (
          <>
            <h2 className="mb-2 text-lg font-bold">{t.onPage} {data && <Badge>{data.chunks.length}</Badge>}</h2>
            {data?.chunks.length ? <ul className="space-y-2">{data.chunks.map((c) => <ChunkRow key={c.id} c={c} onOpen={() => select({ kind: 'chunk', id: c.id })} />)}</ul> : <p>{t.none}</p>}
          </>
        )}
      </aside>
    </div>
  );
}

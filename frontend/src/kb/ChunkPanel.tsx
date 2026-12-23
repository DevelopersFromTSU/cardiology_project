import { useEffect, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { ArrowLeft, Check, Database, Trash2, Undo2, X } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import { kb } from '@/i18n/kb';
import { get, post, put, type FullChunk, type Saved } from './api';
import { Field, Reasons, useNeedAuthor, useSave, when } from './common';

const t = kb.chunk;
interface Point { collection: string; pointId: string; found: boolean; payload?: Record<string, unknown>; dim?: number; vectorHead?: number[]; same?: boolean }

export function ChunkPanel({ book, id, onDirty, onBack, onObject, onMoved }: {
  book: string; id: string; onDirty: (d: boolean) => void; onBack: () => void; onObject: (id: string) => void; onMoved: (c: FullChunk | null) => void;
}) {
  const { data: c, error } = useQuery({ queryKey: ['kb', 'chunk', book, id], queryFn: () => get<FullChunk>(`/books/${book}/chunks/${id}`), retry: false });
  const [text, setText] = useState<string | null>(null);
  const [comment, setComment] = useState('');
  const [showBase, setShowBase] = useState(false);
  const need = useNeedAuthor();
  const [head, body] = c ? [c.text.split('\n\n')[0], c.text.split('\n\n').slice(1).join('\n\n')] : ['', ''];
  const value = text ?? body;
  const dirty = text !== null && text !== body;
  useEffect(() => onDirty(dirty), [dirty, onDirty]);
  const point = useQuery({ queryKey: ['kb', 'vector', book, id, c?.text, c?.needsReview], queryFn: () => get<Point>(`/books/${book}/chunks/${id}/vector`), enabled: showBase && !!c });

  const edit = useSave((b: Record<string, unknown>) => put<Saved>(`/books/${book}/chunks/${id}`, { ...b, seen: c?.text }), (r) => { setText(null); onMoved(r.chunk ?? null); });
  const review = useSave((b: Record<string, unknown>) => post<Saved>(`/books/${book}/chunks/${id}/review`, b), () => setComment(''));
  const busy = edit.isPending || review.isPending;

  if (error) return <div className="space-y-3"><Button size="sm" variant="ghost" onClick={onBack}><ArrowLeft />{t.back}</Button><p>{error.message}</p></div>;
  if (!c) return <SkeletonLines lines={8} />;
  return (
    <div className="space-y-3">
      <Button size="sm" variant="ghost" className="-ml-2" onClick={onBack}><ArrowLeft />{t.back}</Button>
      <div>
        <h2 className="flex flex-wrap items-center gap-2 text-lg font-bold">
          {c.id}
          {c.needsReview ? <Badge variant="warn">{t.needsReview}</Badge> : <Badge variant="ok">{c.review ? t.ok : t.sure}</Badge>}
          {c.edited && <Badge variant="info">{t.edited}</Badge>}
        </h2>
        <p className="text-[0.95rem] text-muted-foreground">{c.path}. {kb.page} {c.page}{c.pageEnd !== c.page && `–${c.pageEnd}`}. {t.score}: {Math.round(c.score * 100)}%</p>
      </div>
      <Reasons items={c.reasons} />
      {c.review && <p className="rounded-md bg-muted px-2 py-1">{t.checkedBy}: {c.review.author}, {when(c.review.at)}, «{c.review.status === 'ok' ? t.ok : t.bad}»{c.review.comment && `. ${c.review.comment}`}</p>}
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="ok" disabled={busy || dirty} onClick={() => need((author) => review.mutate({ author, status: 'ok' }))}><Check />{t.ok}</Button>
        <Button size="sm" variant="outline" disabled={busy || dirty} onClick={() => need((author) => review.mutate({ author, status: 'bad', comment }))}><X />{t.bad}</Button>
        {c.review && <Button size="sm" variant="ghost" disabled={busy || dirty} onClick={() => need((author) => review.mutate({ author, status: 'none' }))}>{t.clear}</Button>}
        <Input className="flex-1 basis-48" placeholder={t.badHint} aria-label={t.badHint} value={comment} onChange={(e) => setComment(e.target.value)} />
      </div>

      {c.type === 'text' ? (
        <>
          <Field label={`${t.text} «${head}»`}><Textarea className="min-h-72 leading-relaxed" value={value} onChange={(e) => setText(e.target.value)} disabled={busy} /></Field>
          <div className="flex flex-wrap gap-2">
            <Button disabled={!dirty || busy} onClick={() => need((author) => edit.mutate({ author, text: value }))}>{busy ? kb.loading : kb.save}</Button>
            {dirty && <Button variant="ghost" onClick={() => setText(null)}>{kb.cancel}</Button>}
            {c.edited && !dirty && <Button variant="outline" disabled={busy} onClick={() => need((author) => edit.mutate({ author, revert: true }))}><Undo2 />{t.revert}</Button>}
            <Button variant="ghost" className="ml-auto text-destructive" disabled={busy || dirty} onClick={() => need((author) => window.confirm(t.removeConfirm) && edit.mutate({ author, delete: true }))}><Trash2 />{t.remove}</Button>
          </div>
          {c.original && <details className="rounded-md border border-border p-2"><summary className="cursor-pointer font-medium">{t.original}</summary><p className="mt-2 whitespace-pre-wrap">{c.original}</p></details>}
        </>
      ) : (
        <>
          <Button onClick={() => onObject(c.object!)}>{c.type === 'table' ? kb.object.table : kb.object.figure} {c.object}</Button>
          <pre className="max-h-96 overflow-auto rounded-md border border-border bg-muted p-2 text-[0.9rem] whitespace-pre-wrap">{c.text}</pre>
        </>
      )}

      <Button variant="outline" size="sm" aria-expanded={showBase} onClick={() => setShowBase(!showBase)}><Database />{showBase ? t.vectorHide : t.vector}</Button>
      {showBase && (point.data ? (
        <div className="space-y-2 rounded-md border border-border p-2 text-[0.9rem]">
          {!point.data.found && <p className="text-err-fg">{t.notInBase}</p>}
          {point.data.found && !point.data.same && <p className="text-err-fg">{t.differs}</p>}
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 [&_dt]:font-semibold">
            <dt>collection</dt><dd>{point.data.collection}</dd>
            <dt>point id</dt><dd className="break-all">{point.data.pointId}</dd>
            {point.data.vectorHead && <><dt>vector</dt><dd className="break-all">{point.data.dim}: [{point.data.vectorHead.join(', ')}, …]</dd></>}
            {Object.entries(point.data.payload ?? {}).map(([k, v]) => <div key={k} className="contents"><dt>{k}</dt><dd className="max-h-60 overflow-auto break-words whitespace-pre-wrap">{typeof v === 'string' ? v : JSON.stringify(v)}</dd></div>)}
          </dl>
        </div>
      ) : point.error ? <p className="text-err-fg">{point.error.message}</p> : <SkeletonLines lines={4} />)}
    </div>
  );
}

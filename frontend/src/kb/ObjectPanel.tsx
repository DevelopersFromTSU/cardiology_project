import { useEffect, useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { ArrowLeft, Move, ScanText, Trash2, Undo2 } from 'lucide-react';
import { toast } from 'sonner';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { Input, Select } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, post, put, url, type Block, type Blocks, type Box, type Obj, type Saved } from './api';
import { BlockEditor } from './BlockEditor';
import { Field, useNeedAuthor, useSave } from './common';

const t = kb.object;

/** Таблица ячейками. Строка из одной ячейки — подзаголовок на всю ширину */
function Grid({ rows, onChange, disabled }: { rows: string[][]; onChange: (r: string[][]) => void; disabled: boolean }) {
  const [at, setAt] = useState<[number, number]>([0, 0]);
  const cols = Math.max(...rows.map((r) => r.length));
  const [r, c] = [Math.min(at[0], rows.length - 1), at[1]];
  const wide = (x: string[]) => x.length === 1 && cols > 1;
  const btn = (label: string, fn: () => void, off = false) => <Button key={label} size="sm" variant="outline" disabled={disabled || off} onClick={fn}>{label}</Button>;
  return (
    <div className="space-y-2">
      <div className="max-h-[26rem] overflow-auto rounded-md border-2 border-border">
        <table className="w-full border-collapse text-[0.9rem]">
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {row.map((cell, j) => (
                  <td key={j} colSpan={wide(row) ? cols : undefined} className={cn('min-w-32 border border-border p-0 align-top', i === r && j === c && 'bg-accent')}>
                    <textarea
                      aria-label={`${t.row} ${i + 1}, ${t.col} ${j + 1}`} value={cell} disabled={disabled} onFocus={() => setAt([i, j])}
                      rows={Math.min(8, Math.max(1, Math.ceil(cell.length / (wide(row) ? 60 : 20))))}
                      onChange={(e) => onChange(rows.map((x, a) => (a === i ? x.map((y, b) => (b === j ? e.target.value : y)) : x)))}
                      className={cn('block w-full resize-none bg-transparent p-1.5 field-sizing-content', (i === 0 || wide(row)) && 'font-semibold')}
                    />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap gap-2">
        {btn(t.addRow, () => onChange([...rows.slice(0, r + 1), Array<string>(cols).fill(''), ...rows.slice(r + 1)]))}
        {btn(t.delRow, () => onChange(rows.filter((_, i) => i !== r)), rows.length < 2)}
        {btn(t.addCol, () => onChange(rows.map((x) => (wide(x) ? x : [...x.slice(0, c + 1), '', ...x.slice(c + 1)]))))}
        {btn(t.delCol, () => onChange(rows.map((x) => (wide(x) ? x : x.filter((_, j) => j !== c)))), cols < 2)}
      </div>
    </div>
  );
}

function BlocksDialog({ book, id, onClose, onText }: { book: string; id: string; onClose: () => void; onText: (title: string, text: string) => void }) {
  const need = useNeedAuthor();
  const { data } = useQuery({ queryKey: ['kb', 'blocks', book, id], queryFn: () => get<Blocks>(`/books/${book}/objects/${id}/blocks`) });
  const [blocks, setBlocks] = useState<Block[] | null>(null);
  const [type, setType] = useState('flowchart');
  const cur = blocks ?? data?.blocks ?? [];
  const save = useSave((author: string) => put<Partial<Saved>>(`/books/${book}/objects/${id}/blocks`, { author, blocks: cur, type }), () => setBlocks(null));
  const read = useMutation({
    mutationFn: () => post<{ title: string; text: string }>(`/books/${book}/objects/${id}/read`, { blocks: cur }),
    onSuccess: (r) => { toast.success(t.rereadDone); onText(r.title, r.text); },
  });
  const close = () => { if (!blocks || window.confirm(kb.unsaved)) onClose(); };
  return (
    <Dialog open onOpenChange={(o) => !o && close()}>
      <DialogContent className="max-w-6xl">
        <DialogTitle>{t.blocksTitle} {id} {data?.inDataset && <Badge variant="ok">{t.inDataset}</Badge>}</DialogTitle>
        <DialogDescription>{t.blocksHint}</DialogDescription>
        {data ? (
          <div className="mt-3 space-y-3">
            <BlockEditor className="max-h-[calc(90vh-22rem)]" src={url(`/books/${book}/objects/${id}/image`)} size={data.size} blocks={cur} onChange={setBlocks} alt={`${t.figure} ${id}`} />
            <div className="flex flex-wrap items-end gap-3">
              {!data.inDataset && <Field label={t.kind} className="w-60"><Select value={type} onChange={(e) => setType(e.target.value)}><TypeOptions /></Select></Field>}
              <Button disabled={save.isPending || !cur.length || (data.inDataset && !blocks)} onClick={() => need((a) => save.mutate(a))}>{t.toDataset}</Button>
              <Button variant="outline" disabled={read.isPending || !cur.length} onClick={() => read.mutate()}><ScanText />{read.isPending ? t.reading : t.reread}</Button>
            </div>
          </div>
        ) : <SkeletonLines lines={8} />}
      </DialogContent>
    </Dialog>
  );
}

export function TypeOptions() {
  const { data } = useQuery({ queryKey: ['kb', 'dataset'], queryFn: () => get<{ types: Record<string, string> }>('/dataset') });
  return <>{Object.entries(data?.types ?? { flowchart: 'Схема' }).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</>;
}

export function ObjectPanel({ book, id, page, box, moving, onMoving, onDirty, onBack, onChunk, onMoved }: {
  book: string; id: string; page: number; box: Box | null; moving: boolean; onMoving: (m: boolean) => void; onDirty: (d: boolean) => void; onBack: () => void; onChunk: (id: string) => void; onMoved: (o: Obj | null) => void;
}) {
  const { data: o, error } = useQuery({ queryKey: ['kb', 'object', book, id], queryFn: () => get<Obj>(`/books/${book}/objects/${id}`), retry: false });
  const [draft, setDraft] = useState<{ title?: string; rows?: string[][]; notes?: string; text?: string }>({});
  const [blocks, setBlocks] = useState(false);
  const need = useNeedAuthor();
  const dirty = Object.keys(draft).length > 0;
  useEffect(() => onDirty(dirty), [dirty, onDirty]);
  const edit = useSave((b: Record<string, unknown>) => put<Saved>(`/books/${book}/objects/${id}`, { ...b, seen: o?.version }), (r) => { setDraft({}); onMoving(false); onMoved(r.object ?? null); });
  const off = edit.isPending;

  if (error) return <div className="space-y-3"><Button size="sm" variant="ghost" onClick={onBack}><ArrowLeft />{kb.chunk.back}</Button><p>{error.message}</p></div>;
  if (!o) return <SkeletonLines lines={8} />;
  const title = draft.title ?? o.title ?? '';
  const rows = draft.rows ?? o.rows ?? [];
  const set = (d: typeof draft) => setDraft({ ...draft, ...d });
  return (
    <div className="space-y-3">
      <Button size="sm" variant="ghost" className="-ml-2" onClick={onBack}><ArrowLeft />{kb.chunk.back}</Button>
      <h2 className="flex flex-wrap items-center gap-2 text-lg font-bold">{o.type === 'table' ? t.table : t.figure} {o.id} {o.edited && <Badge variant="info">{kb.chunk.edited}</Badge>}</h2>
      {o.stale && <p className="rounded-md bg-warn-bg p-2 text-warn-fg">{t.stale}</p>}
      <Field label={t.name}><Input value={title} disabled={off} onChange={(e) => set({ title: e.target.value })} /></Field>
      {o.type === 'table' ? (
        <>
          <Grid rows={rows.length ? rows : [['']]} disabled={off} onChange={(r) => set({ rows: r })} />
          <Field label={t.notes}><Textarea value={draft.notes ?? o.notes?.join('\n') ?? ''} disabled={off} onChange={(e) => set({ notes: e.target.value })} /></Field>
        </>
      ) : (
        <>
          {o.image && <a href={url(`/books/${book}/objects/${id}/image`)} target="_blank" rel="noopener"><img src={url(`/books/${book}/objects/${id}/image?v=${o.version}`)} alt={title || id} className="max-h-72 w-full rounded-md border border-border object-contain" /></a>}
          <Field label={t.content}><Textarea className="min-h-72 leading-relaxed" value={draft.text ?? o.text ?? ''} disabled={off} onChange={(e) => set({ text: e.target.value })} /></Field>
          <p className="text-[0.9rem] text-muted-foreground">{t.contentHint}</p>
          {o.image && <Button variant="outline" size="sm" onClick={() => setBlocks(true)}><ScanText />{t.blocks}</Button>}
        </>
      )}
      <div className="flex flex-wrap gap-2">
        <Button disabled={!dirty || off} onClick={() => need((author) => edit.mutate({ author, title: draft.title, rows: draft.rows, text: draft.text, notes: draft.notes?.split('\n') }))}>{off ? kb.loading : kb.save}</Button>
        {dirty && <Button variant="ghost" onClick={() => setDraft({})}>{kb.cancel}</Button>}
        {o.edited && !o.manual && !dirty && <Button variant="outline" disabled={off} onClick={() => need((author) => edit.mutate({ author, revert: true }))}><Undo2 />{kb.chunk.revert}</Button>}
      </div>
      <div className="flex flex-wrap gap-2 border-t border-border pt-3">
        {moving ? (
          <>
            <Button size="sm" disabled={!box || off} onClick={() => need((author) => edit.mutate({ author, bbox: box }))}>{t.saveBox}</Button>
            <Button size="sm" variant="ghost" onClick={() => onMoving(false)}>{kb.cancel}</Button>
          </>
        ) : page === o.pages[0] && <Button size="sm" variant="outline" disabled={off || dirty} onClick={() => onMoving(true)}><Move />{t.moveBox}</Button>}
        <Button size="sm" variant="ghost" className="ml-auto text-destructive" disabled={off || dirty} onClick={() => need((author) => window.confirm(t.removeConfirm) && edit.mutate({ author, delete: true }))}><Trash2 />{t.remove}</Button>
      </div>
      {moving && <p className="text-[0.95rem] text-muted-foreground">{kb.box.hint}</p>}
      <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">{kb.book.chunks}: {o.chunks.map((c) => <Button key={c} size="sm" variant="link" className="px-1" onClick={() => onChunk(c)}>{c}</Button>)}</div>
      {blocks && <BlocksDialog book={book} id={id} onClose={() => setBlocks(false)} onText={(ti, tx) => { setBlocks(false); setDraft({ ...draft, title: ti, text: tx }); }} />}
    </div>
  );
}

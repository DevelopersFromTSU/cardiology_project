import { useMemo, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ImagePlus, Lock, ScanText, Trash2 } from 'lucide-react';
import { toast } from 'sonner';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input, Select } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { del, form, get, post, put, url, type Block, type Blocks, type DsItem, type Model } from './api';
import { BlockEditor } from './BlockEditor';
import { Field, JobRow, Panel, useDirtyGuard, useJobs, useNeedAuthor, useSave } from './common';

const t = kb.dataset;

function Editor({ id, onDirty, onGone }: { id: string; onDirty: (d: boolean) => void; onGone: () => void }) {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const { data } = useQuery({ queryKey: ['kb', 'ds', id], queryFn: () => get<Blocks>(`/dataset/${id}`) });
  const [blocks, setB] = useState<Block[] | null>(null);
  const change = (b: Block[] | null) => { setB(b); onDirty(!!b); };
  useDirtyGuard(!!blocks);
  const save = useSave((author: string) => put<Record<string, never>>(`/dataset/${id}`, { author, blocks, seen: data?.version }), () => change(null));
  const detect = useMutation({ mutationFn: () => post<Block[]>(`/dataset/${id}/detect`), onSuccess: change });
  const remove = useMutation({ mutationFn: (author: string) => del(`/dataset/${id}?author=${encodeURIComponent(author)}`), onSuccess: () => { onGone(); void qc.invalidateQueries({ queryKey: ['kb'] }); } });
  if (!data) return <SkeletonLines lines={10} />;
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-bold break-all">{data.name}</h2>
      {data.readonly && <p className="flex items-center gap-2 rounded-md bg-muted p-2"><Lock className="size-5 shrink-0" />{t.readonly}</p>}
      <BlockEditor src={url(`/dataset/${id}/image`)} size={data.size} blocks={blocks ?? data.blocks} onChange={change} readonly={data.readonly} alt={data.name ?? id} />
      {!data.readonly && (
        <div className="flex flex-wrap gap-2">
          <Button disabled={!blocks || save.isPending} onClick={() => need((a) => save.mutate(a))}>{kb.save}</Button>
          {blocks && <Button variant="ghost" onClick={() => change(null)}>{kb.cancel}</Button>}
          <Button variant="outline" disabled={detect.isPending} onClick={() => detect.mutate()}><ScanText />{detect.isPending ? kb.loading : t.detect}</Button>
          <Button variant="ghost" className="ml-auto text-destructive" disabled={remove.isPending} onClick={() => need((a) => window.confirm(t.removeConfirm) && remove.mutate(a))}><Trash2 />{t.remove}</Button>
        </div>
      )}
    </div>
  );
}

function Training() {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const { jobs, refresh } = useJobs();
  const { data } = useQuery({ queryKey: ['kb', 'models'], queryFn: () => get<Model[]>('/models') });
  const cur = data?.find((m) => m.current)?.tag ?? '';
  const next = `v${Math.max(7, ...(data ?? []).map((m) => Number(/^v(\d+)$/.exec(m.tag)?.[1] ?? 0))) + 1}`;
  const [f, setF] = useState<{ tag?: string; base?: string; epochs?: string }>({});
  const act = useMutation({ mutationFn: ({ path, body }: { path: string; body: unknown }) => post(path, body), onSuccess: () => { setF({}); void refresh(); } });
  const use = useMutation({ mutationFn: (detector: string) => put('/settings', { detector }), onSuccess: () => qc.invalidateQueries({ queryKey: ['kb'] }) });
  const mine = jobs.filter((j) => j.kind === 'train' || j.kind === 'eval');
  const busy = act.isPending || mine.some((j) => j.status === 'queued' || j.status === 'running');
  return (
    <Panel title={t.models}>
      <ul className="space-y-2">
        {data?.map((m) => (
          <li key={m.tag} className="flex flex-wrap items-center gap-2 border-b border-border pb-1">
            <span className="font-semibold">{m.tag}</span>
            {m.current && <Badge variant="ok">{t.current}</Badge>}
            <span className="flex-1" title={m.eval?.types.map((x) => `${x.type}: ${x.f1}`).join(', ')}>{m.eval ? `F1 ${m.eval.f1} (${m.eval.images})` : t.noEval}</span>
            <Button size="sm" variant="ghost" disabled={busy} onClick={() => need((author) => act.mutate({ path: `/models/${m.tag}/evaluate`, body: { author } }))}>{t.check}</Button>
            {!m.current && <Button size="sm" variant="ghost" disabled={use.isPending} onClick={() => use.mutate(m.tag)}>{t.use}</Button>}
          </li>
        ))}
      </ul>
      <h3 className="mt-4 mb-2 font-bold">{t.train_}</h3>
      <div className="grid grid-cols-3 items-end gap-2">
        <Field label={t.tag}><Input value={f.tag ?? next} onChange={(e) => setF({ ...f, tag: e.target.value })} /></Field>
        <Field label={t.base}><Select value={f.base ?? cur} onChange={(e) => setF({ ...f, base: e.target.value })}>{data?.map((m) => <option key={m.tag}>{m.tag}</option>)}</Select></Field>
        <Field label={t.epochs}><Input type="number" min={1} max={200} value={f.epochs ?? '30'} onChange={(e) => setF({ ...f, epochs: e.target.value })} /></Field>
      </div>
      <Button className="mt-2" disabled={busy || !data} onClick={() => need((author) => act.mutate({ path: '/models/train', body: { author, tag: f.tag ?? next, base: f.base ?? cur, epochs: Number(f.epochs ?? 30) } }))}>{t.start}</Button>
      <p className="mt-2 text-[0.95rem] text-muted-foreground">{t.trainHint}</p>
      {!!mine.length && <ul className="mt-3 space-y-2">{mine.slice(0, 5).map((j) => <JobRow key={j.id} job={j} />)}</ul>}
    </Panel>
  );
}

export function DatasetPage() {
  const input = useRef<HTMLInputElement>(null);
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const { data } = useQuery({ queryKey: ['kb', 'dataset'], queryFn: () => get<{ types: Record<string, string>; items: DsItem[] }>('/dataset') });
  const [sel, setSel] = useState<string | null>(null);
  const [dirty, setDirty] = useState(false);
  const [f, setF] = useState({ type: '', split: '', q: '' });
  const [addType, setAddType] = useState('flowchart');
  const list = useMemo(() => (data?.items ?? []).filter((x) => (!f.type || x.type === f.type) && (!f.split || (f.split === 'mine' ? x.source === 'kb' || x.changed : x.split === f.split)) && x.name.toLowerCase().includes(f.q.toLowerCase())), [data, f]);
  const pick = (id: string | null) => { if (!dirty || window.confirm(kb.unsaved)) { setDirty(false); setSel(id); } };
  const add = useMutation({
    mutationFn: async ({ files, author }: { files: File[]; author: string }) => {
      const out: Blocks[] = [];
      for (const file of files) {                          // по одной: ошибка в одном файле не мешает остальным
        try { out.push(await form<Blocks>('/dataset', { file, type: addType, author })); } catch (e) { toast.error(`${file.name}: ${(e as Error).message}`); }
      }
      return out;
    },
    onSuccess: (r) => { if (r.length) { toast.success(`${t.added}: ${r.length}`); setF({ type: '', split: 'mine', q: '' }); pick(r[0].id); } void qc.invalidateQueries({ queryKey: ['kb'] }); },
  });
  return (
    <div className="grid h-full grid-cols-1 overflow-y-auto max-lg:auto-rows-max lg:grid-cols-[minmax(260px,22rem)_minmax(0,1fr)_minmax(300px,28rem)] lg:overflow-hidden">
      <aside className="flex min-h-0 flex-col gap-2 border-border p-3 lg:border-r-2">
        <h1 className="text-lg font-bold">{t.title}</h1>
        <div className="flex gap-2">
          <Select aria-label={t.type} value={addType} onChange={(e) => setAddType(e.target.value)}>{Object.entries(data?.types ?? {}).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</Select>
          <input ref={input} type="file" accept="image/png,image/jpeg" multiple hidden onChange={(e) => { const files = [...(e.target.files ?? [])]; e.target.value = ''; if (files.length) need((author) => add.mutate({ files, author })); }} />
          <Button disabled={add.isPending} onClick={() => need(() => input.current?.click())}><ImagePlus />{add.isPending ? kb.loading : t.add}</Button>
        </div>
        <div className="grid grid-cols-2 gap-2 border-t border-border pt-2">
          <Select aria-label={t.type} value={f.type} onChange={(e) => setF({ ...f, type: e.target.value })}><option value="">{t.any}</option>{Object.entries(data?.types ?? {}).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</Select>
          <Select aria-label={t.split} value={f.split} onChange={(e) => setF({ ...f, split: e.target.value })}><option value="">{t.splitAny}</option><option value="train">{t.train}</option><option value="val">{t.val}</option><option value="mine">{t.mine}</option></Select>
          <Input className="col-span-2" aria-label={t.find} placeholder={t.find} value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} />
        </div>
        <p>{kb.book.found}: {list.length}</p>
        <ul className="grid min-h-0 flex-1 grid-cols-2 content-start gap-2 overflow-y-auto max-lg:max-h-96">
          {list.map((x) => (
            <li key={x.id}>
              <button type="button" aria-current={x.id === sel} title={x.name} onClick={() => pick(x.id)} className={cn('w-full cursor-pointer rounded-md border-2 border-border p-1 text-left hover:bg-muted', x.id === sel && 'border-primary bg-accent')}>
                <img src={url(`/dataset/${x.id}/image`)} alt="" loading="lazy" decoding="async" className="h-24 w-full bg-white object-contain" />
                <span className="block truncate text-[0.85rem]">{x.name}</span>
                <span className="flex items-center gap-1 text-[0.85rem] text-muted-foreground">{x.split === 'val' && <Lock className="size-4" aria-label={t.val} />}{kb.box.count}: {x.boxes}</span>
              </button>
            </li>
          ))}
        </ul>
      </aside>
      <main className="min-h-0 min-w-0 overflow-y-auto p-3">{sel ? <Editor key={sel} id={sel} onDirty={setDirty} onGone={() => { setDirty(false); setSel(null); }} /> : <p className="p-6 text-center text-lg">{t.pick}</p>}</main>
      <aside className="min-h-0 overflow-y-auto p-3 lg:border-l-2 lg:border-border"><Training /></aside>
    </div>
  );
}

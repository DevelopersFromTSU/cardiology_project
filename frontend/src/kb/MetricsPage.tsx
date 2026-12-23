import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Trash2 } from 'lucide-react';
import { toast } from 'sonner';
import { api } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog';
import { Input, Select } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { del, get, goalsOf, post, put, type Est, type MetricName, type PoolItem, type Question, type Run } from './api';
import { Field, JobRow, Panel, useJobs, useNeedAuthor, when } from './common';
import { HitCard } from './SearchPage';

const t = kb.metrics;
const NAMES = Object.keys(t.names) as MetricName[];
const f2 = (x: number) => x.toFixed(2).replace('.', ',');
const est = (e: Est) => <>{f2(e.mean)}{e.low !== null && e.high !== null && <span className="text-[0.85rem] text-muted-foreground"> ({f2(e.low)}–{f2(e.high)})</span>}</>;

function Results({ run, onOpen }: { run: Run; onOpen: (id: string) => void }) {
  const diff = (e: Est) => (e.low === null || e.high === null ? '—' : e.low > 0 ? `${t.better} +${f2(e.mean)}` : e.high < 0 ? `${t.worse} ${f2(e.mean)}` : t.noDiff);
  const vs = Object.values(run.variants);
  return (
    <div className="space-y-3">
      <p>{when(run.at)}. {t.used}: {run.questions}, {t.people}: {run.cases}. {run.drafts && <Badge variant="warn">{t.draftNote}</Badge>}</p>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead><tr className="border-b-2 border-border"><th className="py-2 pr-3">{t.variant}</th>{NAMES.map((n) => <th key={n} className="pr-3" title={t.help[n]}><abbr title={t.help[n]} className="no-underline">{t.names[n]}</abbr></th>)}<th>{t.unjudged}</th></tr></thead>
          <tbody>
            {vs.map((v) => <tr key={v.title} className="border-b border-border"><th className="py-2 pr-3 font-semibold">{v.title}</th>{NAMES.map((n) => <td key={n} className="pr-3 whitespace-nowrap">{est(v[n])}</td>)}<td>{Math.round(v.unjudged * 100)}%</td></tr>)}
            {run.diff.map((d) => <tr key={d.a} className="border-b border-border bg-muted text-[0.95rem]"><th className="py-2 pr-3 font-normal">{run.variants[d.a].title} {t.vs} «{run.variants[d.b].title}»</th>{NAMES.map((n) => <td key={n} className="pr-3">{diff(d[n])}</td>)}<td /></tr>)}
          </tbody>
        </table>
      </div>
      <p className="text-[0.95rem] text-muted-foreground">{run.cases > 1 ? t.ci : t.fewCases}</p>
      {!!run.worst.length && <details><summary className="cursor-pointer font-medium">{t.worst}</summary><ul className="mt-1 list-disc pl-6">{run.worst.map((w) => <li key={w.id}><button type="button" className="cursor-pointer text-left text-primary underline" onClick={() => onOpen(w.id)}>{w.query}</button> {f2(w.ndcg10)}</li>)}</ul></details>}
    </div>
  );
}

function Judge({ id }: { id: string }) {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const [only, setOnly] = useState(false);
  const { data } = useQuery({ queryKey: ['kb', 'question', id], queryFn: () => get<Question & { items: PoolItem[] }>(`/metrics/queries/${id}`) });
  const rate = useMutation({ mutationFn: (b: { key: string; rel: number | null; author: string }) => put(`/metrics/queries/${id}`, b), onSuccess: () => { void qc.invalidateQueries({ queryKey: ['kb', 'question', id] }); void qc.invalidateQueries({ queryKey: ['kb', 'metrics'] }); } });
  if (!data) return <SkeletonLines lines={8} />;
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-bold">{data.query}</h2>
      <p className="text-muted-foreground">{data.case}{data.goal && `. ${data.goal}`}</p>
      {!data.items.length && <p>{t.noPool}</p>}
      {data.items.some((x) => x.disputed) && <label className="flex items-center gap-2"><input type="checkbox" className="size-5" checked={only} onChange={(e) => setOnly(e.target.checked)} />{t.onlyDisputed}</label>}
      <ol className="space-y-3">
        {data.items.filter((x) => !only || x.disputed).map((x, i) => (
          <HitCard key={x.key} h={{ ...x, score: null }} n={i + 1}>
            <div className="mt-2 flex flex-wrap items-center gap-2 border-t border-border pt-2">
              {t.rate.map((label, r) => (
                <button key={r} type="button" aria-pressed={x.rel === r} disabled={rate.isPending} onClick={() => need((author) => rate.mutate({ key: x.key, rel: r, author }))}
                  className={cn('min-h-11 cursor-pointer rounded-md border-2 border-border px-3 font-medium hover:bg-muted', x.rel === r && ['border-err bg-err-bg', 'border-warn bg-warn-bg', 'border-ok bg-ok-bg'][r])}>{label}</button>
              ))}
              {x.rel !== null && <Button size="sm" variant="ghost" onClick={() => need((author) => rate.mutate({ key: x.key, rel: null, author }))}>{t.clear}</Button>}
              {x.llm !== null && <span className={cn('text-[0.95rem]', x.disputed && 'font-semibold text-warn-fg')}>{t.model}: {x.llm}{x.why && `, ${x.why}`}</span>}
            </div>
          </HitCard>
        ))}
      </ol>
    </div>
  );
}

function AddDialog({ onClose }: { onClose: () => void }) {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const [kase, setKase] = useState('');
  const [text, setText] = useState('');
  const sessions = useQuery({ queryKey: ['sessions', 'kb'], queryFn: () => api.listSessions({ pageSize: 100 }) });
  const add = useMutation({
    mutationFn: ({ items, author }: { items: { case: string; goal: string; query: string }[]; author: string }) => post<{ added: number }>('/metrics/queries', { items, author }),
    onSuccess: (r) => { toast.success(`${t.questions}: +${r.added}`); void qc.invalidateQueries({ queryKey: ['kb', 'metrics'] }); onClose(); },
  });
  const from = useMutation({ mutationFn: async ({ s, author }: { s: string; author: string }) => add.mutateAsync({ items: (await goalsOf(s)).items, author }) });
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent aria-describedby={undefined}>
        <DialogTitle>{t.add}</DialogTitle>
        <div className="mt-3 space-y-3">
          <Field label={t.case}><Input value={kase} onChange={(e) => setKase(e.target.value)} /></Field>
          <Field label={t.addHint}><Textarea className="min-h-40" value={text} onChange={(e) => setText(e.target.value)} /></Field>
          <Button disabled={!text.trim() || add.isPending} onClick={() => need((author) => add.mutate({ author, items: text.split('\n').filter((x) => x.trim()).map((query) => ({ case: kase, goal: '', query })) }))}>{t.add}</Button>
          {!!sessions.data?.items.length && (
            <Field label={t.fromSession} className="border-t border-border pt-3">
              <Select value="" disabled={from.isPending} onChange={(e) => { const s = e.target.value; if (s) need((author) => from.mutate({ s, author })); }}>
                <option value="">{t.session}</option>{sessions.data.items.map((s) => <option key={s.id} value={s.id}>{s.title}</option>)}
              </Select>
            </Field>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

export function MetricsPage() {
  const need = useNeedAuthor();
  const qc = useQueryClient();
  const { jobs, refresh } = useJobs();
  const { data } = useQuery({ queryKey: ['kb', 'metrics'], queryFn: () => get<{ variants: Record<string, string>; queries: Question[]; runs: Run[] }>('/metrics') });
  const [vs, setVs] = useState(['dense_rerank', 'dense', 'hybrid_rerank', 'tree']);
  const [drafts, setDrafts] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const run = useMutation({ mutationFn: (b: { step: string; author: string }) => post('/metrics/run', { ...b, variants: vs, drafts }), onSuccess: refresh });
  const remove = useMutation({ mutationFn: (id: string) => del(`/metrics/queries/${id}`), onSuccess: () => { setSel(null); void qc.invalidateQueries({ queryKey: ['kb', 'metrics'] }); } });
  const mine = jobs.filter((j) => j.kind === 'metrics');
  const busy = run.isPending || mine.some((j) => j.status === 'queued' || j.status === 'running');
  if (!data) return <SkeletonLines lines={10} />;
  const step = (s: string, label: string) => <Button variant="outline" disabled={busy || !data.queries.length || !vs.length} onClick={() => need((author) => run.mutate({ step: s, author }))}>{label}</Button>;
  return (
    <div className="h-full space-y-4 overflow-y-auto p-4">
      <h1 className="text-2xl font-bold">{t.title}</h1>
      <Panel title={t.runs}>
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-2">
          {Object.entries(data.variants).map(([k, v]) => <label key={k} className="flex min-h-11 items-center gap-2"><input type="checkbox" className="size-5" checked={vs.includes(k)} onChange={(e) => setVs(e.target.checked ? [...vs, k] : vs.filter((x) => x !== k))} />{v}</label>)}
        </div>
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {step('pool', t.step1)}{step('suggest', t.step2)}{step('evaluate', t.step3)}
          <label className="flex min-h-11 items-center gap-2"><input type="checkbox" className="size-5" checked={drafts} onChange={(e) => setDrafts(e.target.checked)} />{t.drafts}</label>
        </div>
        {!!mine.length && <ul className="mb-3 space-y-2">{mine.slice(0, 2).map((j) => <JobRow key={j.id} job={j} />)}</ul>}
        {data.runs[0] ? <Results run={data.runs[0]} onOpen={setSel} /> : <p>{t.noRuns}</p>}
        {data.runs.length > 1 && <details className="mt-3"><summary className="cursor-pointer font-medium">{kb.book.history} ({data.runs.length - 1})</summary><div className="mt-2 space-y-6">{data.runs.slice(1).map((r) => <Results key={r.id} run={r} onOpen={setSel} />)}</div></details>}
      </Panel>
      <div className="grid gap-4 lg:grid-cols-[minmax(280px,28rem)_minmax(0,1fr)]">
        <Panel title={`${t.questions}: ${data.queries.length}`} actions={<Button size="sm" onClick={() => setAdding(true)}>{t.add}</Button>}>
          <ul className="max-h-[70vh] space-y-2 overflow-y-auto">
            {data.queries.map((q) => (
              <li key={q.id} className={cn('flex items-start gap-1 rounded-md border-2 border-border', q.id === sel && 'border-primary bg-accent')}>
                <button type="button" className="flex-1 cursor-pointer p-2 text-left" onClick={() => setSel(q.id)}>
                  <span className="line-clamp-2 font-medium">{q.query}</span>
                  <span className="text-[0.9rem] text-muted-foreground">{q.case}. {q.pool ? `${t.pool}: ${q.pool}, ${t.judged}: ${q.judged}` : t.noPool}</span>
                  {!!q.disputed && <Badge variant="warn" className="ml-2">{t.disputed}: {q.disputed}</Badge>}
                </button>
                <Button size="icon" variant="ghost" aria-label={kb.box.del} title={t.removeQ} onClick={() => window.confirm(t.removeQ) && remove.mutate(q.id)}><Trash2 /></Button>
              </li>
            ))}
          </ul>
        </Panel>
        {sel && <Panel><Judge key={sel} id={sel} /></Panel>}
      </div>
      {adding && <AddDialog onClose={() => setAdding(false)} />}
    </div>
  );
}

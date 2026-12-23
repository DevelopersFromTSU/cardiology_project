import { useEffect, useState, type ReactNode } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { Square } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, post, useAuthor, type Job, type Reason, type Saved } from './api';

export const when = (iso: string | number) =>
  new Date(typeof iso === 'number' ? iso * 1000 : iso).toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', year: '2-digit', hour: '2-digit', minute: '2-digit' });

/** Имя обязательно для любой правки: без него вместо запроса показываем подсказку */
export function useNeedAuthor() {
  const author = useAuthor((s) => s.author).trim();
  return (fn: (author: string) => void) => {
    if (author) return fn(author);
    toast.warning(kb.authorNeeded);
    document.getElementById('kb-author')?.focus();
  };
}

/** Правка: после ответа обновляет всё по книге и показывает предупреждение сервиса, если Qdrant не обновился */
export function useSave<A, R extends Partial<Saved>>(fn: (a: A) => Promise<R>, done?: (r: R) => void, text = kb.saved) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: async (r) => {
      if (r.synced === false && r.warning) toast.warning(r.warning, { duration: 12_000 });
      else toast.success(text);
      done?.(r);
      await qc.invalidateQueries({ queryKey: ['kb'] });
    },
  });
}

export function useDirtyGuard(dirty: boolean) {
  useEffect(() => {
    if (!dirty) return;
    const f = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', f);
    return () => window.removeEventListener('beforeunload', f);
  }, [dirty]);
}

export function Reasons({ items }: { items: Reason[] }) {
  if (!items.length) return null;
  return (
    <ul className="space-y-1">
      {items.map((r, i) => (
        <li key={i} className={cn('rounded-md border-l-4 px-2 py-1 text-[0.95rem]', r.level === 'error' ? 'border-err bg-err-bg' : r.level === 'warn' ? 'border-warn bg-warn-bg' : 'border-border bg-muted')}>
          {r.text}
        </li>
      ))}
    </ul>
  );
}

const STATUS: Record<Job['status'], 'ok' | 'warn' | 'err' | 'info' | 'neutral'> = { queued: 'neutral', running: 'info', done: 'ok', error: 'err', stopped: 'warn' };

export function JobRow({ job }: { job: Job }) {
  const [open, setOpen] = useState(false);
  const live = job.status === 'queued' || job.status === 'running';
  const { data } = useQuery({ queryKey: ['kb-job', job.id], queryFn: () => get<Job>(`/jobs/${job.id}`), enabled: open, refetchInterval: live ? 2000 : false });
  const stop = useMutation({ mutationFn: () => post(`/jobs/${job.id}/stop`) });
  return (
    <li className="rounded-md border border-border p-3">
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant={STATUS[job.status]}>{kb.job[job.status]}</Badge>
        <span className="min-w-0 flex-1 font-medium">{job.title}</span>
        <span className="text-[0.9rem] text-muted-foreground">{job.author} {when(job.created)}</span>
        <Button size="sm" variant="ghost" onClick={() => setOpen(!open)} aria-expanded={open}>{kb.job.log}</Button>
        {live && <Button size="sm" variant="outline" disabled={stop.isPending} onClick={() => stop.mutate()}><Square />{kb.job.stop}</Button>}
      </div>
      {live && job.total > 0 && (
        <div className="mt-2 flex items-center gap-2">
          <progress className="h-2 w-full" value={job.done} max={job.total} />
          <span className="whitespace-nowrap text-[0.9rem]">{job.done} / {job.total}</span>
        </div>
      )}
      {job.error && <p className="mt-2 text-err-fg">{job.error}</p>}
      {open && <pre className="mt-2 max-h-72 overflow-auto rounded-md bg-slate-900 p-3 text-[0.8rem] whitespace-pre-wrap text-slate-100">{data?.log?.join('\n') || kb.loading}</pre>}
    </li>
  );
}

/** Список задач; пока что-то идёт — опрашивается, по окончании обновляет остальные данные */
export function useJobs() {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ['kb-jobs'],
    queryFn: () => get<Job[]>('/jobs'),
    refetchInterval: (s) => (s.state.data?.some((j) => j.status === 'queued' || j.status === 'running') ? 2000 : false),
  });
  const active = q.data?.filter((j) => j.status === 'queued' || j.status === 'running').length ?? 0;
  useEffect(() => {
    void qc.invalidateQueries({ queryKey: ['kb'] });
  }, [active, qc]);
  return { jobs: q.data ?? [], refresh: () => qc.invalidateQueries({ queryKey: ['kb-jobs'] }) };
}

export function Panel({ title, actions, children, className }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn('rounded-lg border-2 border-border bg-background p-4', className)}>
      {(title || actions) && (
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {title && <h2 className="flex-1 text-lg font-bold">{title}</h2>}
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export const Field = ({ label, children, className }: { label: string; children: ReactNode; className?: string }) => (
  <label className={cn('block', className)}>
    <span className="mb-1 block text-[0.95rem] font-medium">{label}</span>
    {children}
  </label>
);

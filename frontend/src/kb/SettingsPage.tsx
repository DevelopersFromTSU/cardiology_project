import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { toast } from 'sonner';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input, Select } from '@/components/ui/input';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { get, post, put, type Model } from './api';
import { Field, Panel } from './common';

const t = kb.settings;
interface Provider { id: string; title: string; ready: boolean; model: string; vision: boolean }
interface Settings { roles: Record<string, string>; current: Record<string, string>; providers: Provider[] }

function OpenRouter({ value, onSave }: { value: string; onSave: (v: string) => void }) {
  const [v, setV] = useState(value.slice(11));
  return <form className="mt-2 flex gap-2" onSubmit={(e) => { e.preventDefault(); onSave(`openrouter:${v.trim()}`); }}><Input aria-label={t.openrouter} placeholder={t.openrouter} value={v} onChange={(e) => setV(e.target.value)} /><Button type="submit" disabled={!v.trim()}>{kb.save}</Button></form>;
}

export function SettingsPage() {
  const qc = useQueryClient();
  const { data } = useQuery({ queryKey: ['kb', 'settings'], queryFn: () => get<Settings>('/settings') });
  const models = useQuery({ queryKey: ['kb', 'models'], queryFn: () => get<Model[]>('/models') });
  const [open, setOpen] = useState<string | null>(null);        // роль, для которой вписывают модель OpenRouter
  const save = useMutation({ mutationFn: (b: Record<string, string>) => put('/settings', b), onSuccess: () => { toast.success(kb.saved); setOpen(null); void qc.invalidateQueries({ queryKey: ['kb'] }); } });
  const test = useMutation({ mutationFn: (provider: string) => post<{ ok: boolean; answer?: string; error?: string }>('/settings/test', { provider }) });
  if (!data) return <SkeletonLines lines={8} />;
  const kindOf = (v: string) => (v.startsWith('openrouter:') ? 'openrouter:' : v);
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-4 p-4 md:p-6">
        <h1 className="text-2xl font-bold">{t.title}</h1>
        <Panel>
          <div className="space-y-4">
            {Object.entries(data.roles).map(([role, title]) => (
              <div key={role}>
                <Field label={title}>
                  <Select value={open === role ? 'openrouter:' : kindOf(data.current[role])} disabled={save.isPending} onChange={(e) => (e.target.value === 'openrouter:' ? setOpen(role) : (setOpen(null), save.mutate({ [role]: e.target.value })))}>
                    {data.providers.map((p) => <option key={p.id} value={p.id} disabled={!p.ready || (role === 'vision' && !p.vision)}>{p.title}{p.model && `: ${p.model}`}{!p.ready ? ` (${t.noKey})` : !p.vision ? ` (${t.textOnly})` : ''}</option>)}
                  </Select>
                </Field>
                {(open === role || kindOf(data.current[role]) === 'openrouter:') && <OpenRouter value={kindOf(data.current[role]) === 'openrouter:' ? data.current[role] : ''} onSave={(v) => save.mutate({ [role]: v })} />}
              </div>
            ))}
            <Field label={t.detector}><Select value={data.current.detector} disabled={save.isPending} onChange={(e) => save.mutate({ detector: e.target.value })}>{models.data?.map((m) => <option key={m.tag} value={m.tag}>{m.tag}{m.eval && `: F1 ${m.eval.f1}`}</option>)}</Select></Field>
          </div>
          <p className="mt-4 text-muted-foreground">{t.hint}</p>
        </Panel>
        <Panel title={t.test}>
          <ul className="space-y-2">
            {[...new Set(['vision', 'joints', 'text'].map((r) => data.current[r]))].concat(data.providers.filter((p) => p.ready && p.id !== 'openrouter:').map((p) => p.id)).filter((x, i, a) => a.indexOf(x) === i).map((p) => (
              <li key={p} className="flex flex-wrap items-center gap-2">
                <span className="flex-1 font-medium">{data.providers.find((x) => x.id === p)?.title ?? p}</span>
                {test.variables === p && test.data && (test.data.ok ? <Badge variant="ok">{t.ok}</Badge> : <span className="basis-full text-err-fg">{test.data.error}</span>)}
                <Button size="sm" variant="outline" disabled={test.isPending} onClick={() => test.mutate(p)}>{test.isPending && test.variables === p ? kb.loading : t.test}</Button>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </div>
  );
}

import { useMemo, useState } from 'react';
import { AlertTriangle, Check, ChevronDown, ChevronRight, Copy, ScrollText } from 'lucide-react';
import type { LlmCall, Session } from '@/api';
import { EmptyState } from '@/components/ui/empty-state';
import { SkeletonLines } from '@/components/ui/skeleton';
import { useLlmCalls } from '@/hooks/queries';
import { formatInt, formatMs } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

const STEP: Record<string, string> = {
  facts: '1. Извлечение фактов из анкеты',
  facts_retry: '1а. Факты, повтор (ответ был оборван)',
  rewrite: '2. Поисковый запрос к базе КР',
  sections: '2а. Выбор разделов КР',
  draft: '3. Черновик',
  draft_retry: '3а. Черновик, повтор (ответ был не JSON)',
  draft_incomplete: '3б. Черновик, повтор (ответ был неполным)',
  chat_draft: 'Вопрос по черновику',
  chat_qa: 'Вопрос по рекомендациям',
  other: 'Вызов модели',
};

/** Разбивка сообщения на части: факты / анкета и фрагменты КР — чтобы видеть, что занимает запрос */
function parts(c: LlmCall): [string, number][] {
  const sys = c.system?.length ?? 0;
  const p = c.prompt ?? '';
  const i = p.indexOf('ФРАГМЕНТЫ РЕКОМЕНДАЦИЙ:');
  if (i === -1)
    return [
      [ru.llmCalls.system, sys],
      [ru.llmCalls.message, p.length],
    ];
  return [
    [ru.llmCalls.system, sys],
    [ru.llmCalls.patient, i],
    [ru.llmCalls.fragments, p.length - i],
  ];
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        });
      }}
      className="inline-flex min-h-9 items-center gap-1 rounded-md px-2 text-sm text-primary hover:bg-muted cursor-pointer [&_svg]:size-4"
    >
      {done ? <Check /> : <Copy />}
      {done ? ru.llmCalls.copied : ru.llmCalls.copy}
    </button>
  );
}

function TextBlock({ title, text }: { title: string; text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-md border border-border">
      <div className="flex items-center justify-between gap-2 bg-muted px-2">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="inline-flex min-h-9 flex-1 items-center gap-1 text-left text-sm font-semibold cursor-pointer [&_svg]:size-4"
        >
          {open ? <ChevronDown /> : <ChevronRight />}
          <span>
            {title}{' '}
            <span className="whitespace-nowrap font-normal text-muted-foreground">
              · {formatInt(text.length)} {ru.llmCalls.chars}
            </span>
          </span>
        </button>
        <CopyButton text={text} />
      </div>
      {open && (
        <pre className="max-h-[28rem] overflow-auto whitespace-pre-wrap break-words p-2 font-mono text-[0.8rem] leading-snug">
          {text || '—'}
        </pre>
      )}
    </div>
  );
}

function CallCard({ c }: { c: LlmCall }) {
  const [open, setOpen] = useState(false);
  const ps = parts(c);
  const total = ps.reduce((a, [, n]) => a + n, 0) || 1;
  const full = `### ${ru.llmCalls.system}\n${c.system ?? ''}\n\n### ${ru.llmCalls.message}\n${c.prompt ?? ''}\n\n### ${ru.llmCalls.answer}\n${c.answer ?? ''}`;
  return (
    <li className={cn('rounded-lg border-2', c.error ? 'border-err' : 'border-border')}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-start gap-2 p-2 text-left cursor-pointer [&_svg]:mt-1 [&_svg]:size-4 [&_svg]:shrink-0"
      >
        {open ? <ChevronDown /> : <ChevronRight />}
        <span className="min-w-0 flex-1">
          <span className="block font-semibold">{STEP[c.step] ?? c.step}</span>
          <span className="block text-sm text-muted-foreground">
            {c.model || '—'} · {formatInt(c.promptTokens)} → {formatInt(c.completionTokens)} tok ·{' '}
            {formatMs(c.ms)}
            {c.temperature != null && ` · t=${c.temperature}`}
            {c.maxTokens != null && ` · ${ru.llmCalls.limit} ${formatInt(c.maxTokens)}`}
            {c.reasoningTokens != null &&
              ` · ${ru.llmCalls.reasoning} ${formatInt(c.reasoningTokens)}`}
            {c.finishReason &&
              ` · ${ru.llmCalls.finish[c.finishReason as keyof typeof ru.llmCalls.finish] ?? c.finishReason}`}
          </span>
          {c.finishReason === 'length' && (
            <span className="mt-1 flex items-start gap-1 text-sm text-warn-fg">
              <AlertTriangle className="!mt-0.5" />
              {ru.llmCalls.cutOff}
            </span>
          )}
          {c.error && (
            <span className="mt-1 flex items-start gap-1 text-sm text-err-fg">
              <AlertTriangle className="!mt-0.5" />
              {c.error}
            </span>
          )}
        </span>
      </button>
      {open && (
        <div className="space-y-2 border-t border-border p-2">
          {c.system === undefined ? (
            <p className="rounded-md bg-warn-bg p-2 text-sm text-warn-fg">{ru.llmCalls.noTexts}</p>
          ) : (
            <>
              <div>
                <p className="mb-1 text-sm font-semibold">{ru.llmCalls.composition}</p>
                <div className="flex h-3 overflow-hidden rounded bg-muted" aria-hidden>
                  {ps.map(([name, n], i) => (
                    <div
                      key={name}
                      title={`${name}: ${Math.round((n / total) * 100)} %`}
                      className={cn(
                        'h-full',
                        ['bg-slate-500', 'bg-primary', 'bg-amber-500'][i % 3],
                      )}
                      style={{ width: `${(n / total) * 100}%` }}
                    />
                  ))}
                </div>
                <ul className="mt-1 flex flex-wrap gap-x-3 text-sm">
                  {ps.map(([name, n], i) => (
                    <li key={name} className="inline-flex items-center gap-1">
                      <span
                        aria-hidden
                        className={cn(
                          'size-2.5 rounded-sm',
                          ['bg-slate-500', 'bg-primary', 'bg-amber-500'][i % 3],
                        )}
                      />
                      {name}: {Math.round((n / total) * 100)} %
                    </li>
                  ))}
                </ul>
              </div>
              <TextBlock title={ru.llmCalls.system} text={c.system ?? ''} />
              <TextBlock title={ru.llmCalls.message} text={c.prompt ?? ''} />
              <TextBlock title={ru.llmCalls.answer} text={c.answer ?? ''} />
              <div className="flex justify-end">
                <CopyButton text={full} />
              </div>
            </>
          )}
        </div>
      )}
    </li>
  );
}

export function LlmCallsPanel({ session }: { session: Session }) {
  const { data, isLoading } = useLlmCalls(session.id);
  const runs = useMemo(() => {
    const m = new Map<string, { label: string; calls: LlmCall[] }>();
    for (const c of data?.items ?? []) {
      if (!m.has(c.runId)) m.set(c.runId, { label: c.runLabel, calls: [] });
      m.get(c.runId)!.calls.push(c);
    }
    return [...m.values()].reverse(); // свежие сверху
  }, [data]);

  if (isLoading) return <SkeletonLines lines={6} />;
  if (!data || data.items.length === 0)
    return (
      <EmptyState
        icon={<ScrollText />}
        title={ru.llmCalls.empty}
        hint={data && !data.enabled ? ru.llmCalls.disabled : ru.llmCalls.emptyHint}
      />
    );

  return (
    <div className="space-y-4 p-3">
      <p className="text-sm text-muted-foreground">{ru.llmCalls.intro}</p>
      {runs.map((r, i) => (
        <section key={i}>
          <h3 className="mb-2 font-bold">
            {r.label}
            <span className="ml-2 font-normal text-muted-foreground">
              · {formatInt(r.calls.reduce((a, c) => a + c.totalTokens, 0))} tok
            </span>
          </h3>
          <ul className="space-y-2">
            {r.calls.map((c) => (
              <CallCard key={c.id} c={c} />
            ))}
          </ul>
        </section>
      ))}
    </div>
  );
}

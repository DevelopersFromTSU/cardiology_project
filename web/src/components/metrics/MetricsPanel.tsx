import { BarChart3 } from 'lucide-react';
import type { Session } from '@/api';
import { EmptyState } from '@/components/ui/empty-state';
import { SkeletonLines } from '@/components/ui/skeleton';
import { useMessages } from '@/hooks/queries';
import { useIsResearcher } from '@/store/ui';
import { formatDateTime, formatInt, formatMs } from '@/lib/format';
import { ru } from '@/i18n/ru';

export function MetricsPanel({ session }: { session: Session }) {
  const { data, isLoading } = useMessages(session.id);
  const researcher = useIsResearcher();
  if (isLoading) return <SkeletonLines lines={6} />;
  const msgs = (data ?? []).filter((m) => m.timing || m.usage);
  if (msgs.length === 0) return <EmptyState icon={<BarChart3 />} title={ru.metrics.empty} />;

  if (!researcher) {
    return (
      <div className="space-y-3 p-3">
        <h3 className="text-lg font-bold">{ru.chat.responseTime}</h3>
        <ul className="space-y-1">
          {msgs.map((m) => (
            <li key={m.id} className="flex justify-between gap-2 border-b border-muted py-1">
              <span>{formatDateTime(m.createdAt)}</span>
              <span className="font-semibold tabular-nums">{formatMs(m.timing?.totalMs)}</span>
            </li>
          ))}
        </ul>
        <p className="rounded-md bg-accent p-2 text-accent-foreground">{ru.metrics.hiddenForDoctor}</p>
      </div>
    );
  }

  const st = session.stats;
  const models = [...new Set(msgs.map((m) => m.usage?.model).filter(Boolean))].join(', ');
  const chunksTotal = msgs.reduce((a, m) => a + (m.chunkRefs?.length ?? 0), 0);
  const citedTotal = msgs.reduce((a, m) => a + (m.chunkRefs?.filter((c) => c.cited).length ?? 0), 0);
  const agg: [string, string][] = [
    [ru.metrics.promptTokens, formatInt(st?.tokensPrompt)],
    [ru.metrics.completionTokens, formatInt(st?.tokensCompletion)],
    [ru.metrics.totalTokens, formatInt(st?.tokensTotal)],
    [ru.metrics.model, models || '—'],
    [ru.metrics.total, formatMs(st?.totalLatencyMs)],
    [ru.metrics.chunks, String(chunksTotal)],
    [ru.metrics.cited, String(citedTotal)],
    [ru.metrics.statements, String(st?.statementsCount ?? 0)],
    [ru.metrics.errors, String(st?.errorsCount ?? 0)],
  ];

  return (
    <div className="space-y-4 p-3">
      <section>
        <h3 className="mb-2 text-lg font-bold">{ru.metrics.session}</h3>
        <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1">
          {agg.map(([k, v]) => (
            <div key={k} className="contents">
              <dt>{k}</dt>
              <dd className="text-right font-semibold tabular-nums">{v}</dd>
            </div>
          ))}
        </dl>
      </section>

      {session.files.length > 0 && (
        <section>
          <h3 className="mb-2 text-lg font-bold">{ru.metrics.fileProcessing}</h3>
          <ul className="space-y-1">
            {session.files.map((f) => (
              <li key={f.id} className="flex justify-between gap-2">
                <span className="min-w-0 truncate" title={f.name}>
                  {f.name}
                </span>
                <span className="font-semibold tabular-nums">{formatMs(f.processingMs)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section>
        <h3 className="mb-2 text-lg font-bold">{ru.metrics.perMessage}</h3>
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={ru.metrics.perMessage}>
          <table className="w-full text-[0.9rem]">
            <thead className="bg-muted">
              <tr>
                <th className="p-1 text-left">Время</th>
                <th className="p-1 text-left">Режим</th>
                <th className="p-1 text-right">Токены</th>
                <th className="p-1 text-right">TTFT</th>
                <th className="p-1 text-right">Всего</th>
                <th className="p-1 text-right">Поиск</th>
                <th className="p-1 text-right">Генер.</th>
                <th className="p-1 text-right">Вериф.</th>
                <th className="p-1 text-right">Чанки</th>
              </tr>
            </thead>
            <tbody>
              {msgs.map((m) => (
                <tr key={m.id} className="border-b border-muted">
                  <td className="p-1">{new Date(m.createdAt).toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' })}</td>
                  <td className="p-1">{m.role === 'system' ? 'черновик' : m.mode === 'qa' ? 'Q&A' : 'чат'}</td>
                  <td className="p-1 text-right tabular-nums">{formatInt(m.usage?.totalTokens)}</td>
                  <td className="p-1 text-right tabular-nums">{formatMs(m.timing?.ttftMs)}</td>
                  <td className="p-1 text-right tabular-nums">{formatMs(m.timing?.totalMs)}</td>
                  <td className="p-1 text-right tabular-nums">{formatMs(m.timing?.retrievalMs)}</td>
                  <td className="p-1 text-right tabular-nums">{formatMs(m.timing?.generationMs)}</td>
                  <td className="p-1 text-right tabular-nums">{formatMs(m.timing?.verificationMs)}</td>
                  <td className="p-1 text-right tabular-nums">
                    {m.chunkRefs?.length ?? 0}/{m.chunkRefs?.filter((c) => c.cited).length ?? 0}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

import { Link, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { SessionStatusBadge } from '@/components/sessions/StatusBadge';
import { ExportMenu } from '@/components/chat/ExportMenu';
import { useBatch } from '@/hooks/queries';
import { useIsResearcher } from '@/store/ui';
import { formatDateTime, formatInt, formatMs } from '@/lib/format';
import { ru } from '@/i18n/ru';

export function BatchView() {
  const { id } = useParams<{ id: string }>();
  const { data, isLoading, isError } = useBatch(id);
  const researcher = useIsResearcher();
  const navigate = useNavigate();

  if (isLoading) return <SkeletonLines lines={10} />;
  if (isError || !data)
    return (
      <EmptyState
        title={ru.batch.notFound}
        action={
          <Button asChild>
            <Link to="/">{ru.batch.backToList}</Link>
          </Button>
        }
      />
    );

  const done = data.rows.filter((r) => r.status === 'ready' || r.status === 'error').length;
  const totals = data.rows.reduce(
    (a, r) => ({ st: a.st + r.statementsCount, err: a.err + r.errorsCount, tok: a.tok + r.tokensTotal, ms: a.ms + r.totalMs }),
    { st: 0, err: 0, tok: 0, ms: 0 },
  );

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl space-y-4 p-4 md:p-6">
        <Button variant="ghost" asChild>
          <Link to="/">
            <ArrowLeft />
            {ru.batch.backToList}
          </Link>
        </Button>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex-1">
            <h1 className="text-2xl font-bold">{ru.batch.title}</h1>
            <p className="text-muted-foreground">{formatDateTime(data.createdAt)}</p>
          </div>
          <ExportMenu kind="batch" id={data.id} name={`Пакет ${formatDateTime(data.createdAt)}`} />
        </div>
        <div>
          <p className="mb-1 font-semibold" aria-live="polite">
            {ru.batch.progress(done, data.rows.length)}
          </p>
          <div className="h-3 overflow-hidden rounded bg-muted" role="progressbar" aria-valuenow={done} aria-valuemin={0} aria-valuemax={data.rows.length}>
            <div className="h-full bg-ok transition-all" style={{ width: `${(done / Math.max(1, data.rows.length)) * 100}%` }} />
          </div>
        </div>
        <div className="overflow-x-auto rounded-lg border-2 border-border">
          <table className="w-full">
            <thead className="bg-muted">
              <tr>
                <th className="p-3 text-left">{ru.batch.file}</th>
                <th className="p-3 text-left">{ru.batch.status}</th>
                <th className="p-3 text-right">{ru.batch.statements}</th>
                <th className="p-3 text-right">{ru.batch.errors}</th>
                {researcher && <th className="p-3 text-right">{ru.batch.tokens}</th>}
                <th className="p-3 text-right">{ru.batch.time}</th>
              </tr>
            </thead>
            <tbody>
              {data.rows.map((r) => (
                <tr
                  key={r.sessionId}
                  tabIndex={0}
                  role="link"
                  aria-label={`${ru.batch.open}: ${r.fileName}`}
                  onClick={() => navigate(`/sessions/${r.sessionId}`)}
                  onKeyDown={(e) => e.key === 'Enter' && navigate(`/sessions/${r.sessionId}`)}
                  className="cursor-pointer border-t border-border hover:bg-accent"
                >
                  <td className="p-3 font-medium">{r.fileName}</td>
                  <td className="p-3">
                    <SessionStatusBadge status={r.status} />
                  </td>
                  <td className="p-3 text-right tabular-nums">{r.statementsCount}</td>
                  <td className={`p-3 text-right tabular-nums ${r.errorsCount ? 'font-bold text-err' : ''}`}>
                    {r.errorsCount}
                  </td>
                  {researcher && <td className="p-3 text-right tabular-nums">{formatInt(r.tokensTotal)}</td>}
                  <td className="p-3 text-right tabular-nums">{formatMs(r.totalMs)}</td>
                </tr>
              ))}
            </tbody>
            <tfoot className="border-t-2 border-border bg-muted font-semibold">
              <tr>
                <td className="p-3" colSpan={2}>
                  Итого
                </td>
                <td className="p-3 text-right tabular-nums">{totals.st}</td>
                <td className="p-3 text-right tabular-nums">{totals.err}</td>
                {researcher && <td className="p-3 text-right tabular-nums">{formatInt(totals.tok)}</td>}
                <td className="p-3 text-right tabular-nums">{formatMs(totals.ms)}</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </div>
    </div>
  );
}

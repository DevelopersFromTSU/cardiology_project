import { RotateCcw } from 'lucide-react';
import type { SessionFile } from '@/api';
import { Button } from '@/components/ui/button';
import { FileStatusBadge } from './StatusBadge';
import { useRetryFile } from '@/hooks/queries';
import { formatBytes, formatMs } from '@/lib/format';
import { ru } from '@/i18n/ru';
import { useIsResearcher } from '@/store/ui';

const ORDER = ['pending', 'uploading', 'parsing', 'generating', 'ready'] as const;

export function FileProgressList({ sessionId, files }: { sessionId: string; files: SessionFile[] }) {
  const retry = useRetryFile(sessionId);
  const researcher = useIsResearcher();
  if (files.length === 0) return null;
  return (
    <ul className="space-y-2" aria-label={ru.sessions.files}>
      {files.map((f, i) => {
        const step = ORDER.indexOf(f.status as (typeof ORDER)[number]);
        return (
          <li key={f.id} className="rounded-md border border-border bg-background p-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold">{i === 0 ? ru.upload.questionnaire : ru.upload.extra}:</span>
              <span className="min-w-0 flex-1 truncate" title={f.name}>
                {f.name}
              </span>
              <span className="text-muted-foreground">{formatBytes(f.size)}</span>
              {researcher && f.processingMs !== undefined && (
                <span className="text-muted-foreground">· {formatMs(f.processingMs)}</span>
              )}
              <FileStatusBadge status={f.status} />
            </div>
            {f.status !== 'ready' && f.status !== 'error' && (
              <div
                className="mt-2 h-2 overflow-hidden rounded bg-muted"
                role="progressbar"
                aria-valuemin={0}
                aria-valuemax={4}
                aria-valuenow={Math.max(step, 0)}
                aria-label={ru.fileStatus[f.status]}
              >
                <div
                  className="h-full bg-primary transition-all"
                  style={{ width: `${((Math.max(step, 0) + 1) / ORDER.length) * 100}%` }}
                />
              </div>
            )}
            {f.status === 'error' && (
              <div className="mt-2 flex flex-wrap items-center gap-3 rounded-md bg-err-bg p-2 text-err-fg">
                <span className="flex-1">{f.error ?? ru.status.error}</span>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={retry.isPending}
                  onClick={() => retry.mutate(f.id)}
                >
                  <RotateCcw />
                  {ru.common.retry}
                </Button>
              </div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

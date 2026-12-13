import { Link } from 'react-router-dom';
import { AlertTriangle, FileText } from 'lucide-react';
import type { Session } from '@/api';
import { SessionStatusBadge } from './StatusBadge';
import { formatDateTime } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function SessionListItem({ s, active }: { s: Session; active?: boolean }) {
  const errors = s.stats?.errorsCount ?? 0;
  return (
    <Link
      to={`/sessions/${s.id}`}
      aria-current={active ? 'page' : undefined}
      className={cn(
        'block rounded-lg border-2 p-3 hover:bg-muted',
        active ? 'border-primary bg-accent' : 'border-transparent',
      )}
    >
      <div className="flex items-start gap-2">
        <FileText className="mt-1 size-5 shrink-0" aria-hidden />
        <span className="min-w-0 flex-1 break-words font-semibold leading-snug">{s.title}</span>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <SessionStatusBadge status={s.status} />
        {errors > 0 && (
          <span
            className="inline-flex items-center gap-1 rounded-md border border-err bg-err-bg px-2 py-0.5 text-sm font-semibold text-err-fg"
            title={ru.sessions.errorsCount(errors)}
          >
            <AlertTriangle className="size-4" aria-hidden />
            {ru.sessions.errorsCount(errors)}
          </span>
        )}
      </div>
      <div className="mt-1 text-[0.95rem] text-muted-foreground">{formatDateTime(s.updatedAt)}</div>
    </Link>
  );
}

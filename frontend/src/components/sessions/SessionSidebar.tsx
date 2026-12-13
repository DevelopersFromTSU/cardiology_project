import { useState } from 'react';
import { Plus } from 'lucide-react';
import type { SessionListParams } from '@/api';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { SessionFilters } from './SessionFilters';
import { SessionListItem } from './SessionListItem';
import { UploadDialog } from './UploadDialog';
import { useSessions } from '@/hooks/queries';
import { ru } from '@/i18n/ru';

export function SessionSidebar({ activeId }: { activeId?: string }) {
  const [params, setParams] = useState<SessionListParams>({});
  const [open, setOpen] = useState(false);
  const { data, isLoading } = useSessions(params);
  const filtered = !!(params.q || params.status || params.from);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="space-y-3 border-b border-border p-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-lg font-bold">{ru.sessions.listTitle}</h2>
          <Button size="sm" onClick={() => setOpen(true)}>
            <Plus />
            {ru.sessions.newSession}
          </Button>
        </div>
        <SessionFilters value={params} onChange={setParams} compact />
      </div>
      <nav className="min-h-0 flex-1 overflow-y-auto p-2" aria-label={ru.sessions.listTitle}>
        {isLoading ? (
          <SkeletonLines lines={6} />
        ) : data && data.items.length > 0 ? (
          <ul className="space-y-1">
            {data.items.map((s) => (
              <li key={s.id}>
                <SessionListItem s={s} active={s.id === activeId} />
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState
            title={filtered ? ru.sessions.notFound : ru.sessions.empty}
            hint={filtered ? ru.sessions.notFoundHint : ru.sessions.emptyHint}
          />
        )}
      </nav>
      <UploadDialog kind="single" open={open} onOpenChange={setOpen} />
    </div>
  );
}

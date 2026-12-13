import { useState } from 'react';
import { Files, Plus } from 'lucide-react';
import type { SessionListParams } from '@/api';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { SessionFilters } from '@/components/sessions/SessionFilters';
import { SessionListItem } from '@/components/sessions/SessionListItem';
import { UploadDialog, type UploadKind } from '@/components/sessions/UploadDialog';
import { useSessions } from '@/hooks/queries';
import { ru } from '@/i18n/ru';

export function SessionsList() {
  const [params, setParams] = useState<SessionListParams>({});
  const [dialog, setDialog] = useState<UploadKind | null>(null);
  const { data, isLoading } = useSessions(params);
  const filtered = !!(params.q || params.status || params.from);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-5 p-4 md:p-6">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="flex-1 text-2xl font-bold">{ru.sessions.listTitle}</h1>
          <Button size="lg" onClick={() => setDialog('single')}>
            <Plus />
            {ru.sessions.newSession}
          </Button>
          <Button size="lg" variant="outline" onClick={() => setDialog('batch')}>
            <Files />
            {ru.sessions.batchUpload}
          </Button>
        </div>
        <SessionFilters value={params} onChange={setParams} />
        {isLoading ? (
          <SkeletonLines lines={8} />
        ) : data && data.items.length > 0 ? (
          <ul className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {data.items.map((s) => (
              <li key={s.id} className="rounded-lg border-2 border-border">
                <SessionListItem s={s} />
              </li>
            ))}
          </ul>
        ) : (
          <EmptyState
            title={filtered ? ru.sessions.notFound : ru.sessions.empty}
            hint={filtered ? ru.sessions.notFoundHint : ru.sessions.emptyHint}
            action={
              !filtered && (
                <Button onClick={() => setDialog('single')}>
                  <Plus />
                  {ru.sessions.newSession}
                </Button>
              )
            }
          />
        )}
      </div>
      <UploadDialog kind={dialog ?? 'single'} open={dialog !== null} onOpenChange={(v) => !v && setDialog(null)} />
    </div>
  );
}

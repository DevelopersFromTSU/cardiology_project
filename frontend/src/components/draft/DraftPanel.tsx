import { Fragment } from 'react';
import { ClipboardList } from 'lucide-react';
import type { Session } from '@/api';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { StatementItem } from './StatementItem';
import { useDraft } from '@/hooks/queries';
import { ru } from '@/i18n/ru';

export function DraftPanel({ session }: { session: Session }) {
  const { data, isLoading } = useDraft(session.id);
  const generating = session.status === 'processing';
  if (isLoading || (generating && !data?.length)) return <SkeletonLines lines={8} />;
  if (!data || data.length === 0)
    return <EmptyState icon={<ClipboardList />} title={ru.draft.empty} hint={ru.draft.emptyHint} />;

  const marked = data.filter((s) => s.feedback).length;
  const errors = data.filter((s) => s.feedback?.verdict === 'error').length;
  return (
    <div className="space-y-3 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-lg font-bold">{ru.draft.title}</h3>
        <span>
          Размечено {marked} из {data.length}
          {errors > 0 && <span className="font-semibold text-err"> · ошибок: {errors}</span>}
        </span>
      </div>
      <ol className="space-y-3">
        {data.map((st, i) => (
          <Fragment key={st.id}>
            {st.section && st.section !== data[i - 1]?.section && (
              <li className="list-none pt-2">
                <h4 className="border-b-2 border-primary pb-1 text-base font-bold text-primary">
                  {st.section}
                </h4>
              </li>
            )}
            <StatementItem sessionId={session.id} st={st} index={i} />
          </Fragment>
        ))}
      </ol>
    </div>
  );
}

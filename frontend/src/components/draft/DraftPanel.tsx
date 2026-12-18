import { Fragment } from 'react';
import { AlertTriangle, ClipboardList } from 'lucide-react';
import type { Session } from '@/api';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { StatementItem } from './StatementItem';
import { useDraft, useMessages } from '@/hooks/queries';
import { ru } from '@/i18n/ru';

export function DraftPanel({ session }: { session: Session }) {
  const { data, isLoading } = useDraft(session.id);
  const { data: msgs } = useMessages(session.id);
  // предупреждение последней обработки анкеты (черновик без разделов 6–8 и т.п.)
  const warning = [...(msgs ?? [])]
    .reverse()
    .find((m) => m.role === 'system' && m.chunkRefs)?.warning;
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
      <p className="rounded-md border-l-4 border-warn bg-warn-bg px-3 py-2 text-sm text-warn-fg">
        {ru.draft.status}
      </p>
      {warning && (
        <p
          role="alert"
          className="flex items-start gap-2 rounded-md border-l-4 border-err bg-err-bg px-3 py-2 text-sm font-semibold text-err-fg [&_svg]:mt-0.5 [&_svg]:size-4 [&_svg]:shrink-0"
        >
          <AlertTriangle />
          {warning}
        </p>
      )}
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

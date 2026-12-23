import { useRef } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery } from '@tanstack/react-query';
import { FileUp, RefreshCw } from 'lucide-react';
import { toast } from 'sonner';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { SkeletonLines } from '@/components/ui/skeleton';
import { kb } from '@/i18n/kb';
import { form, get, post, type Book } from './api';
import { JobRow, Panel, useJobs, useNeedAuthor } from './common';

const t = kb.books;

export function BooksPage() {
  const input = useRef<HTMLInputElement>(null);
  const need = useNeedAuthor();
  const { jobs, refresh } = useJobs();
  const { data, isLoading } = useQuery({ queryKey: ['kb', 'books'], queryFn: () => get<Book[]>('/books') });
  const upload = useMutation({
    mutationFn: ({ file, author }: { file: File; author: string }) => form('/books', { file, author }),
    onSuccess: () => toast.success(t.started),
    onSettled: refresh,
  });
  const run = useMutation({ mutationFn: ({ path, body }: { path: string; body: unknown }) => post(path, body), onSuccess: refresh });
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl space-y-5 p-4 md:p-6">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="flex-1 text-2xl font-bold">{t.title}</h1>
          <input ref={input} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (file) need((author) => upload.mutate({ file, author }));
          }} />
          <Button size="lg" disabled={upload.isPending} onClick={() => need(() => input.current?.click())}><FileUp />{upload.isPending ? kb.loading : t.upload}</Button>
        </div>
        <p className="text-muted-foreground">{t.uploadHint}</p>
        {isLoading ? <SkeletonLines lines={8} /> : (
          <ul className="space-y-3">
            {data?.map((b) => (
              <li key={b.id} className="rounded-lg border-2 border-border p-4">
                <div className="flex flex-wrap items-center gap-2">
                  {b.ready ? <Link to={`/kb/books/${b.id}`} className="flex-1 text-lg font-semibold text-primary hover:underline">{b.title}</Link> : <span className="flex-1 text-lg font-semibold">{b.title}</span>}
                  {!b.pdf && <Badge variant="err">{t.noPdf}</Badge>}
                  {b.job && <Badge variant="info">{kb.job[b.job.status]}</Badge>}
                  {!b.ready && !b.job && <Badge variant="warn">{t.notReady}</Badge>}
                  {!!b.needsReview && <Link to={`/kb/books/${b.id}?tab=chunks&only=review`}><Badge variant="warn">{t.review}: {b.needsReview}</Badge></Link>}
                </div>
                {b.ready && (
                  <p className="mt-1 text-muted-foreground">
                    {b.pages} {t.pages}, {b.chunks} {t.chunks}, {b.tables} {t.tables}, {b.figures} {t.figures}. {t.reviewed}: {b.reviewed}, {t.edited}: {b.edited}, {t.summaries}: {b.summaries} {kb.book.of} {b.nodes}
                  </p>
                )}
                <div className="mt-2 flex flex-wrap gap-2">
                  {b.ready && <Button size="sm" variant="outline" disabled={!!b.job || run.isPending} onClick={() => need((author) => run.mutate({ path: `/books/${b.id}/build`, body: { author } }))}><RefreshCw />{t.sync}</Button>}
                  {b.ready && b.summaries !== b.nodes && <Button size="sm" variant="outline" disabled={!!b.job || run.isPending} onClick={() => need((author) => run.mutate({ path: `/books/${b.id}/summaries`, body: { author } }))}>{t.makeSummaries}</Button>}
                  {b.pdf && <Button size="sm" variant="ghost" disabled={!!b.job || run.isPending} onClick={() => need((author) => window.confirm(t.rebuildConfirm) && run.mutate({ path: `/books/${b.id}/build`, body: { author, full: true } }))}>{t.rebuild}</Button>}
                </div>
              </li>
            ))}
          </ul>
        )}
        <Panel title={t.jobs}>
          {jobs.length ? <ul className="space-y-2">{jobs.slice(0, 8).map((j) => <JobRow key={j.id} job={j} />)}</ul> : <p>{t.noJobs}</p>}
        </Panel>
      </div>
    </div>
  );
}

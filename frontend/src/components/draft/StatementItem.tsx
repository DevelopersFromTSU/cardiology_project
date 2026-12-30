import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Info,
  ExternalLink,
  Loader2,
  ShieldCheck,
  ThumbsUp,
  XCircle,
} from 'lucide-react';
import { toast } from 'sonner';
import { ERROR_TAGS, type DraftStatement, type ErrorTag } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { useFeedback, useVerifyStatement } from '@/hooks/queries';
import { useIsResearcher, useUi } from '@/store/ui';
import { formatScore } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function VerificationBadge({ v }: { v: DraftStatement['verification'] }) {
  if (v === 'ok')
    return (
      <Badge variant="ok">
        <CheckCircle2 />
        {ru.draft.verification.ok}
      </Badge>
    );
  if (v === 'failed')
    return (
      <Badge variant="warn">
        <AlertTriangle />
        {ru.draft.verification.failed}
      </Badge>
    );
  return (
    <Badge variant="neutral">
      <Info />
      {ru.draft.verification.pending}
    </Badge>
  );
}

function FeedbackBadge({ st }: { st: DraftStatement }) {
  if (!st.feedback) return <span className="text-muted-foreground">{ru.draft.notMarked}</span>;
  if (st.feedback.verdict === 'correct')
    return (
      <Badge variant="ok">
        <ThumbsUp />
        {ru.draft.markedCorrect}
      </Badge>
    );
  return (
    <Badge variant="err">
      <XCircle />
      {ru.draft.markedError}: {st.feedback.tags.map((t) => ru.errorTag[t]).join(', ')}
    </Badge>
  );
}

export function StatementItem({
  sessionId,
  st,
  index,
}: {
  sessionId: string;
  st: DraftStatement;
  index: number;
}) {
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [tags, setTags] = useState<ErrorTag[]>(st.feedback?.verdict === 'error' ? st.feedback.tags : []);
  const [comment, setComment] = useState(st.feedback?.comment ?? '');
  const feedback = useFeedback(sessionId);
  const verify = useVerifyStatement(sessionId);
  const openChunk = useUi((s) => s.openChunk);
  const researcher = useIsResearcher();

  const verdict = st.feedback?.verdict;
  const border =
    verdict === 'error' ? 'border-err' : verdict === 'correct' ? 'border-ok' : 'border-border';

  const toggleTag = (t: ErrorTag) =>
    setTags((p) => (p.includes(t) ? p.filter((x) => x !== t) : [...p, t]));

  const saveError = () => {
    if (tags.length === 0) {
      toast.error(ru.draft.chooseTag);
      return;
    }
    feedback.mutate(
      { statementId: st.id, input: { verdict: 'error', tags, comment } },
      { onSuccess: () => setEditing(false) },
    );
  };

  const markCorrect = () => {
    setEditing(false);
    setTags([]);
    feedback.mutate({ statementId: st.id, input: { verdict: 'correct', tags: [], comment } });
  };

  return (
    <li className={cn('rounded-lg border-2 bg-background', border)}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-start gap-2 p-3 text-left hover:bg-muted cursor-pointer rounded-t-lg"
      >
        {open ? (
          <ChevronDown className="mt-1 size-5 shrink-0" aria-hidden />
        ) : (
          <ChevronRight className="mt-1 size-5 shrink-0" aria-hidden />
        )}
        <span className="font-bold">{index + 1}.</span>
        <span className="flex-1">{st.text}</span>
      </button>
      <div className="flex flex-wrap items-center gap-2 px-3 pb-2">
        <VerificationBadge v={st.verification} />
        <FeedbackBadge st={st} />
      </div>
      {st.doubt && (
        <p className="flex items-start gap-1.5 px-3 pb-2 text-sm text-warn-fg">
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
          {st.doubt}
        </p>
      )}

      {open && (
        <div className="space-y-3 border-t border-border p-3">
          <div>
            <h4 className="mb-1 font-semibold">{ru.draft.citations}</h4>
            {st.citations.length === 0 ? (
              <p className="text-muted-foreground">{ru.draft.noCitations}</p>
            ) : (
              <ul className="space-y-2">
                {st.citations.map((c) => (
                  <li key={c.chunkId} className="rounded-md bg-muted p-2">
                    <p className="font-semibold">{c.documentTitle}</p>
                    <p>
                      {ru.common.page} {c.page}
                      {c.clause ? `, ${ru.common.clause} ${c.clause}` : ''}
                      {researcher && ` · ${ru.draft.score}: ${formatScore(c.score)}`}
                    </p>
                    <blockquote className="my-1 border-l-4 border-primary pl-3 italic">«{c.quote}»</blockquote>
                    <Button variant="link" size="sm" className="px-0" onClick={() => openChunk(c.chunkId)}>
                      <ExternalLink />
                      {ru.draft.openInSources}
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </div>
          <Button
            variant="outline"
            size="sm"
            disabled={verify.isPending}
            onClick={() => verify.mutate(st.id)}
          >
            {verify.isPending ? <Loader2 className="animate-spin" /> : <ShieldCheck />}
            {verify.isPending ? ru.chat.rechecking : ru.draft.recheck}
          </Button>
        </div>
      )}

      {/* Панель разметки */}
      <div className="flex flex-wrap gap-2 border-t border-border p-3">
        <Button
          variant={verdict === 'correct' ? 'ok' : 'outline'}
          size="sm"
          disabled={feedback.isPending}
          onClick={markCorrect}
          aria-pressed={verdict === 'correct'}
        >
          <ThumbsUp />
          {ru.draft.markCorrect}
        </Button>
        <Button
          variant={verdict === 'error' ? 'destructive' : 'outline'}
          size="sm"
          onClick={() => setEditing((v) => !v)}
          aria-expanded={editing}
        >
          <XCircle />
          {ru.draft.markError}
        </Button>
      </div>
      {editing && (
        <div className="space-y-3 border-t border-border bg-muted p-3">
          <fieldset>
            <legend className="mb-2 font-semibold">{ru.draft.tags}</legend>
            <div className="grid gap-1">
              {ERROR_TAGS.map((t) => (
                <label key={t} className="flex min-h-11 items-center gap-3 rounded-md px-2 hover:bg-background cursor-pointer">
                  <input
                    type="checkbox"
                    className="size-5 accent-[var(--color-destructive)]"
                    checked={tags.includes(t)}
                    onChange={() => toggleTag(t)}
                  />
                  {ru.errorTag[t]}
                </label>
              ))}
            </div>
          </fieldset>
          <label className="block">
            <span className="mb-1 block font-semibold">{ru.draft.comment}</span>
            <Textarea value={comment} onChange={(e) => setComment(e.target.value)} rows={2} />
          </label>
          <div className="flex flex-wrap gap-2">
            <Button variant="destructive" onClick={saveError} disabled={feedback.isPending}>
              {ru.draft.saveFeedback}
            </Button>
            <Button variant="outline" onClick={() => setEditing(false)}>
              {ru.common.cancel}
            </Button>
          </div>
        </div>
      )}
    </li>
  );
}

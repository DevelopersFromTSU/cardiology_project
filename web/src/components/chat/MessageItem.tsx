import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { AlertCircle, CheckCircle2, Info, Loader2, OctagonX, ShieldCheck, Stethoscope, Bot } from 'lucide-react';
import type { ChatMessage } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { MessageMetrics } from './MessageMetrics';
import { CitedSources } from './CitedSources';
import { useVerifyMessage } from '@/hooks/queries';
import { formatDateTime } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function MessageItem({ m }: { m: ChatMessage }) {
  if (m.role === 'system') return <SystemMessage m={m} />;
  if (m.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-lg bg-accent px-4 py-3 text-accent-foreground">
          <div className="mb-1 flex items-center gap-2 font-semibold">
            <Stethoscope className="size-5" aria-hidden />
            {ru.chat.you}
            <span className="font-normal">· {formatDateTime(m.createdAt)}</span>
          </div>
          <p className="whitespace-pre-wrap">{m.content}</p>
        </div>
      </div>
    );
  }
  return <AssistantMessage m={m} />;
}

function SystemMessage({ m }: { m: ChatMessage }) {
  return (
    <div className="rounded-lg border-2 border-ok bg-ok-bg px-4 py-3 text-ok-fg" role="status">
      <div className="flex items-center gap-2 font-semibold">
        <Info className="size-5" aria-hidden />
        {ru.chat.system}: {m.content}
      </div>
      <div className="text-foreground">
        <MessageMetrics m={m} />
      </div>
    </div>
  );
}

function AssistantMessage({ m }: { m: ChatMessage }) {
  const verify = useVerifyMessage(m.sessionId);
  const local = m.id.startsWith('local-');
  const canRecheck = !local && (m.status === 'done' || m.status === 'aborted');
  return (
    <div className="rounded-lg border-2 border-border bg-background px-4 py-3">
      <div className="mb-1 flex flex-wrap items-center gap-2">
        <Bot className="size-5" aria-hidden />
        <span className="font-semibold">{ru.chat.assistant}</span>
        <span className="text-muted-foreground">· {formatDateTime(m.createdAt)}</span>
        {m.status === 'aborted' && (
          <Badge variant="warn">
            <OctagonX />
            {ru.chat.aborted}
          </Badge>
        )}
        {m.verification === 'ok' && (
          <Badge variant="ok">
            <CheckCircle2 />
            {ru.chat.verified}
          </Badge>
        )}
        {m.verification === 'failed' && (
          <Badge variant="err">
            <AlertCircle />
            {ru.chat.notVerified}
          </Badge>
        )}
      </div>
      {m.status === 'streaming' && !m.content ? (
        <div className="flex items-center gap-2 py-2" role="status">
          <Loader2 className="size-5 animate-spin" aria-hidden />
          {ru.common.loading}
        </div>
      ) : (
        <div className={cn('prose-chat', m.status === 'streaming' && 'stream-cursor')} aria-live="polite">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
        </div>
      )}
      {m.status === 'error' && (
        <p className="mt-2 rounded-md bg-err-bg p-2 text-err-fg" role="alert">
          {ru.chat.errorReply}
          {m.error ? `: ${m.error}` : ''}
        </p>
      )}
      {m.status !== 'streaming' && <CitedSources chunks={m.chunkRefs} />}
      <div className="flex flex-wrap items-end justify-between gap-2">
        <MessageMetrics m={m} />
        {canRecheck && (
          <Button
            variant="outline"
            size="sm"
            className="mt-2"
            disabled={verify.isPending}
            onClick={() => verify.mutate(m.id)}
          >
            {verify.isPending ? <Loader2 className="animate-spin" /> : <ShieldCheck />}
            {verify.isPending ? ru.chat.rechecking : ru.chat.recheck}
          </Button>
        )}
      </div>
    </div>
  );
}

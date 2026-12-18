import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';
import { ArrowUpToLine, BookOpen, ClipboardList, MessageSquareText, ScrollText, Send, Square } from 'lucide-react';
import type { ChatMode, Session } from '@/api';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { MessageItem } from './MessageItem';
import { ExportMenu } from './ExportMenu';
import { LogsPanel } from '@/components/logs/LogsPanel';
import { useMessages } from '@/hooks/queries';
import { mergeMessages, useChatStream } from '@/hooks/useChatStream';
import { useUi } from '@/store/ui';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function ChatPanel({ session }: { session: Session }) {
  const mode: ChatMode = useUi((s) => s.modeBySession[session.id] ?? 'draft');
  const setMode = useUi((s) => s.setMode);
  const { data: serverMsgs, isLoading } = useMessages(session.id, mode);
  const stream = useChatStream(session.id);
  const [text, setText] = useState('');
  const listRef = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const [showTop, setShowTop] = useState(false);
  // окно чата можно сменить на журнал обработки (удобно, пока анкета обрабатывается)
  const [view, setView] = useState<'chat' | 'logs'>('chat');

  const messages = mergeMessages(serverMsgs ?? [], stream, mode);
  const lastContent = messages.at(-1)?.content.length ?? 0;

  // автопрокрутка к последнему, если пользователь не отлистал вверх
  useLayoutEffect(() => {
    const el = listRef.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [messages.length, lastContent, mode, view]);

  useEffect(() => {
    stick.current = true;
  }, [mode, session.id]);

  const onScroll = () => {
    const el = listRef.current;
    if (!el) return;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
    setShowTop(el.scrollTop > 400);
  };

  const submit = () => {
    const t = text.trim();
    if (!t || stream.isStreaming) return;
    setText('');
    stick.current = true;
    void stream.send(mode, t);
  };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <section className="flex h-full min-h-0 flex-col" aria-label={ru.layout.chat}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-3 py-2">
        <div role="radiogroup" aria-label="Режим чата" className="inline-flex gap-1 rounded-lg bg-muted p-1">
          <ModeButton active={view === 'chat' && mode === 'draft'} onClick={() => { setView('chat'); setMode(session.id, 'draft'); }}>
            <ClipboardList />
            {ru.chat.modeDraft}
          </ModeButton>
          <ModeButton active={view === 'chat' && mode === 'qa'} onClick={() => { setView('chat'); setMode(session.id, 'qa'); }}>
            <BookOpen />
            {ru.chat.modeQa}
          </ModeButton>
          <ModeButton active={view === 'logs'} onClick={() => setView('logs')}>
            <ScrollText />
            {ru.chat.modeLogs}
          </ModeButton>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {view === 'chat' && showTop && (
            <Button
              variant="secondary"
              onClick={() => listRef.current?.scrollTo({ top: 0, behavior: 'smooth' })}
            >
              <ArrowUpToLine />
              {ru.common.toTop}
            </Button>
          )}
          <ExportMenu kind="session" id={session.id} name={session.title} />
        </div>
      </div>

      {view === 'logs' ? (
        <div className="min-h-0 flex-1">
          <LogsPanel session={session} />
        </div>
      ) : (
      <>
      <div ref={listRef} onScroll={onScroll} className="relative min-h-0 flex-1 overflow-y-auto px-3 py-4">
        {mode === 'qa' && (
          <div className="mb-4 flex items-center gap-3" role="separator">
            <div className="h-0.5 flex-1 bg-primary" />
            <span className="font-semibold text-primary">{ru.chat.qaDivider}</span>
            <div className="h-0.5 flex-1 bg-primary" />
          </div>
        )}
        {isLoading ? (
          <SkeletonLines lines={5} />
        ) : messages.length === 0 ? (
          <EmptyState
            icon={<MessageSquareText />}
            title={mode === 'draft' ? ru.chat.emptyDraft : ru.chat.emptyQa}
            hint={mode === 'draft' ? ru.chat.emptyDraftHint : ru.chat.emptyQaHint}
          />
        ) : (
          <ol className="mx-auto max-w-3xl space-y-4">
            {messages.map((m) => (
              <li key={m.id}>
                <MessageItem m={m} />
              </li>
            ))}
          </ol>
        )}
      </div>

      <div className="border-t border-border p-3">
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <label className="flex-1">
            <span className="sr-only">{mode === 'draft' ? ru.chat.placeholderDraft : ru.chat.placeholderQa}</span>
            <Textarea
              rows={2}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={onKey}
              placeholder={mode === 'draft' ? ru.chat.placeholderDraft : ru.chat.placeholderQa}
            />
          </label>
          {stream.isStreaming ? (
            <Button variant="destructive" size="lg" onClick={stream.stop}>
              <Square />
              {ru.chat.stop}
            </Button>
          ) : (
            <Button size="lg" onClick={submit} disabled={!text.trim()}>
              <Send />
              {ru.chat.send}
            </Button>
          )}
        </div>
      </div>
      </>
      )}
    </section>
  );
}

function ModeButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={active}
      onClick={onClick}
      className={cn(
        'inline-flex min-h-11 items-center gap-2 rounded-md px-3 font-medium [&_svg]:size-5 cursor-pointer',
        active ? 'bg-primary text-primary-foreground shadow' : 'hover:bg-slate-200',
      )}
    >
      {children}
    </button>
  );
}

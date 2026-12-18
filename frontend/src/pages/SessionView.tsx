import { useEffect, useRef } from 'react';
import { Link, useParams } from 'react-router-dom';
import { MessageSquare, PanelRightClose, PanelRightOpen, PanelLeftClose, PanelLeftOpen, List, LayoutPanelLeft } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Dialog, SheetContent } from '@/components/ui/dialog';
import { SkeletonLines } from '@/components/ui/skeleton';
import { EmptyState } from '@/components/ui/empty-state';
import { SessionSidebar } from '@/components/sessions/SessionSidebar';
import { SessionHeader } from '@/components/sessions/SessionHeader';
import { ChatPanel } from '@/components/chat/ChatPanel';
import { RightPanel } from '@/components/layout/RightPanel';
import { useInvalidateSession, useSession } from '@/hooks/queries';
import { useIsMobile, useIsWide } from '@/hooks/useMediaQuery';
import { useUi, type MobileTab } from '@/store/ui';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function SessionView() {
  const { id } = useParams<{ id: string }>();
  const { data: session, isLoading, isError } = useSession(id);
  const wide = useIsWide();
  const mobile = useIsMobile();
  const ui = useUi();

  // когда обработка файлов завершилась — подтягиваем черновик и системное сообщение
  const invalidate = useInvalidateSession();
  const prevStatus = useRef(session?.status);
  useEffect(() => {
    if (session && prevStatus.current === 'processing' && session.status !== 'processing') {
      void invalidate(session.id);
    }
    prevStatus.current = session?.status;
  }, [session?.status, session?.id, session, invalidate]);

  useEffect(() => {
    if (session) ui.setLastSession(session.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.id]);

  const leftToggle = !mobile && ui.leftCollapsed && (
    <Button variant="outline" size="sm" onClick={ui.toggleLeft} title={ru.layout.expandLeftHint}>
      <PanelLeftOpen />
      {ru.layout.expandLeft}
    </Button>
  );

  const rightToggle = mobile ? null : wide ? (
    ui.rightCollapsed && (
      <Button variant="outline" size="sm" onClick={ui.toggleRight}>
        <PanelRightOpen />
        {ru.layout.expandRight}
      </Button>
    )
  ) : (
    <Button variant="outline" size="sm" onClick={() => ui.setDrawerOpen(true)}>
      <PanelRightOpen />
      {ru.layout.panel}
    </Button>
  );

  const center = isLoading ? (
    <SkeletonLines lines={8} />
  ) : isError || !session ? (
    <EmptyState
      title={ru.sessions.sessionNotFound}
      action={
        <Button asChild>
          <Link to="/">{ru.batch.backToList}</Link>
        </Button>
      }
    />
  ) : (
    <div className="flex h-full min-h-0 flex-col">
      <SessionHeader
        key={session.id}
        session={session}
        actions={
          (leftToggle || rightToggle) && (
            <>
              {leftToggle}
              {rightToggle}
            </>
          )
        }
      />
      <div className="min-h-0 flex-1">
        <ChatPanel key={session.id} session={session} />
      </div>
    </div>
  );

  // < 768 px — одна колонка с табами
  if (mobile) {
    const tabs: [MobileTab, string, React.ReactNode][] = [
      ['sessions', ru.sessions.listTitle, <List key="s" />],
      ['chat', ru.layout.chat, <MessageSquare key="c" />],
      ['panel', ru.layout.panel, <LayoutPanelLeft key="p" />],
    ];
    return (
      <div className="flex h-full min-h-0 flex-col">
        <nav className="grid grid-cols-3 gap-1 border-b border-border bg-muted p-1">
          {tabs.map(([t, label, icon]) => (
            <button
              key={t}
              type="button"
              onClick={() => ui.setMobileTab(t)}
              aria-current={ui.mobileTab === t}
              className={cn(
                'inline-flex min-h-11 items-center justify-center gap-2 rounded-md font-medium [&_svg]:size-5 cursor-pointer',
                ui.mobileTab === t ? 'bg-background text-primary shadow' : '',
              )}
            >
              {icon}
              {label}
            </button>
          ))}
        </nav>
        <div className="min-h-0 flex-1">
          {ui.mobileTab === 'sessions' && <SessionSidebar activeId={id} />}
          {ui.mobileTab === 'chat' && center}
          {ui.mobileTab === 'panel' && session && <RightPanel session={session} />}
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0">
      {!ui.leftCollapsed && (
        <aside className="flex w-[17rem] shrink-0 flex-col border-r-2 border-border">
          <div className="flex justify-end border-b border-border px-2 pt-1">
            <Button variant="ghost" size="sm" onClick={ui.toggleLeft}>
              <PanelLeftClose />
              {ru.layout.collapseLeft}
            </Button>
          </div>
          <div className="min-h-0 flex-1">
            <SessionSidebar activeId={id} />
          </div>
        </aside>
      )}
      <main className="min-w-0 flex-1">
        {center}
      </main>
      {session && wide && !ui.rightCollapsed && (
        <aside className="flex w-[24.5rem] shrink-0 flex-col border-l-2 border-border">
          <div className="flex justify-end border-b border-border px-2 pt-1">
            <Button variant="ghost" size="sm" onClick={ui.toggleRight}>
              <PanelRightClose />
              {ru.layout.collapseRight}
            </Button>
          </div>
          <div className="min-h-0 flex-1">
            <RightPanel session={session} />
          </div>
        </aside>
      )}
      {session && !wide && (
        <Dialog open={ui.drawerOpen} onOpenChange={ui.setDrawerOpen}>
          <SheetContent title={ru.layout.panel}>
            <RightPanel session={session} />
          </SheetContent>
        </Dialog>
      )}
    </div>
  );
}

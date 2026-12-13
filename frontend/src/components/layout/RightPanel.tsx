import { BarChart3, BookOpen, ClipboardList, ScrollText } from 'lucide-react';
import type { Session } from '@/api';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { DraftPanel } from '@/components/draft/DraftPanel';
import { SourcesPanel } from '@/components/sources/SourcesPanel';
import { MetricsPanel } from '@/components/metrics/MetricsPanel';
import { LlmCallsPanel } from '@/components/llmcalls/LlmCallsPanel';
import { useIsResearcher, useUi, type RightTab } from '@/store/ui';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function RightPanel({ session }: { session: Session }) {
  const tab = useUi((s) => s.rightTab);
  const setTab = useUi((s) => s.setRightTab);
  const researcher = useIsResearcher();
  // вкладка «Запросы» — только для исследователя; врачу, переключившемуся из неё, показываем черновик
  const value = !researcher && tab === 'llm' ? 'draft' : tab;
  return (
    <Tabs value={value} onValueChange={(v) => setTab(v as RightTab)} className="flex h-full min-h-0 flex-col">
      <TabsList className={cn('m-2 grid', researcher ? 'grid-cols-4 [&>button]:gap-1 [&>button]:px-1 [&>button]:text-[0.85rem] [&_svg]:!size-4' : 'grid-cols-3')}>
        <TabsTrigger value="draft">
          <ClipboardList />
          {ru.draft.tab}
        </TabsTrigger>
        <TabsTrigger value="sources">
          <BookOpen />
          {ru.sources.tab}
        </TabsTrigger>
        <TabsTrigger value="metrics">
          <BarChart3 />
          {ru.metrics.tab}
        </TabsTrigger>
        {researcher && (
          <TabsTrigger value="llm">
            <ScrollText />
            {ru.llmCalls.tab}
          </TabsTrigger>
        )}
      </TabsList>
      <TabsContent value="draft" className="min-h-0 flex-1 overflow-y-auto">
        <DraftPanel session={session} />
      </TabsContent>
      <TabsContent value="sources" className="min-h-0 flex-1">
        <SourcesPanel session={session} />
      </TabsContent>
      <TabsContent value="metrics" className="min-h-0 flex-1 overflow-y-auto">
        <MetricsPanel session={session} />
      </TabsContent>
      {researcher && (
        <TabsContent value="llm" className="min-h-0 flex-1 overflow-y-auto">
          <LlmCallsPanel session={session} />
        </TabsContent>
      )}
    </Tabs>
  );
}

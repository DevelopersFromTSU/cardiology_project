import { BarChart3, BookOpen, ClipboardList } from 'lucide-react';
import type { Session } from '@/api';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { DraftPanel } from '@/components/draft/DraftPanel';
import { SourcesPanel } from '@/components/sources/SourcesPanel';
import { MetricsPanel } from '@/components/metrics/MetricsPanel';
import { useUi, type RightTab } from '@/store/ui';
import { ru } from '@/i18n/ru';

export function RightPanel({ session }: { session: Session }) {
  const tab = useUi((s) => s.rightTab);
  const setTab = useUi((s) => s.setRightTab);
  return (
    <Tabs value={tab} onValueChange={(v) => setTab(v as RightTab)} className="flex h-full min-h-0 flex-col">
      <TabsList className="m-2 grid grid-cols-3">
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
    </Tabs>
  );
}

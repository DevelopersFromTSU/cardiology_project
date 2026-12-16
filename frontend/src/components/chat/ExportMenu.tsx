import { useState } from 'react';
import { BarChart3, BookOpen, Braces, Download, FileText, FileType, Package, ScrollText } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { useExport, useExportReport } from '@/hooks/queries';
import { useIsResearcher } from '@/store/ui';
import type { ExportFormat, ReportFormat, ReportPart } from '@/api';
import { ru } from '@/i18n/ru';

const REPORTS: { parts: ReportPart[]; format: ReportFormat; label: string; file: string; icon: JSX.Element }[] = [
  { parts: ['draft', 'sources', 'metrics', 'llm'], format: 'md', label: ru.chat.reportAll, file: 'полный отчёт', icon: <Package /> },
  { parts: ['sources'], format: 'md', label: ru.chat.reportSources, file: 'источники и цитаты', icon: <BookOpen /> },
  { parts: ['metrics'], format: 'md', label: ru.chat.reportMetrics, file: 'метрики', icon: <BarChart3 /> },
  { parts: ['llm'], format: 'md', label: ru.chat.reportLlm, file: 'запросы к модели', icon: <ScrollText /> },
  { parts: ['draft', 'sources', 'metrics', 'llm'], format: 'json', label: ru.chat.reportJson, file: 'данные', icon: <Braces /> },
];

export function ExportMenu({ kind, id, name }: { kind: 'session' | 'batch'; id: string; name: string }) {
  const [open, setOpen] = useState(false);
  const exp = useExport();
  const rep = useExportReport();
  const researcher = useIsResearcher();
  const safe = name.replace(/[\\/:*?"<>|]+/g, '_');
  const done = { onSuccess: () => setOpen(false), onError: (e: unknown) => toast.error(e instanceof Error ? e.message : ru.common.networkError) };
  const run = (format: ExportFormat) => exp.mutate({ kind, id, format, name: safe }, done);
  const busy = exp.isPending || rep.isPending;
  return (
    <div className="relative">
      <Button variant="outline" onClick={() => setOpen((v) => !v)} aria-expanded={open} aria-haspopup="menu">
        <Download />
        {kind === 'batch' ? ru.batch.exportAll : ru.chat.export}
      </Button>
      {open && (
        <div
          role="menu"
          className="absolute right-0 z-30 mt-1 flex w-72 flex-col gap-1 rounded-md border-2 border-border bg-background p-1 shadow-lg"
        >
          <Button role="menuitem" variant="ghost" className="justify-start" disabled={busy} onClick={() => run('docx')}>
            <FileType />
            {ru.chat.exportDocx}
          </Button>
          <Button role="menuitem" variant="ghost" className="justify-start" disabled={busy} onClick={() => run('txt')}>
            <FileText />
            {ru.chat.exportTxt}
          </Button>
          {kind === 'session' && researcher && (
            <>
              <p className="mt-1 border-t border-border px-3 pt-2 text-sm font-semibold text-muted-foreground">
                {ru.chat.reportHeading}
              </p>
              {REPORTS.map((r) => (
                <Button
                  key={r.file}
                  role="menuitem"
                  variant="ghost"
                  className="justify-start"
                  disabled={busy}
                  onClick={() => rep.mutate({ id, parts: r.parts, format: r.format, name: safe, label: r.file }, done)}
                >
                  {r.icon}
                  {r.label}
                </Button>
              ))}
            </>
          )}
        </div>
      )}
    </div>
  );
}

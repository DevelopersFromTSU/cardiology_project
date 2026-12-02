import { useState } from 'react';
import { Download, FileText, FileType } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { useExport } from '@/hooks/queries';
import type { ExportFormat } from '@/api';
import { ru } from '@/i18n/ru';

export function ExportMenu({ kind, id, name }: { kind: 'session' | 'batch'; id: string; name: string }) {
  const [open, setOpen] = useState(false);
  const exp = useExport();
  const run = (format: ExportFormat) =>
    exp.mutate(
      { kind, id, format, name: name.replace(/[\\/:*?"<>|]+/g, '_') },
      {
        onSuccess: () => setOpen(false),
        onError: (e) => toast.error(e instanceof Error ? e.message : ru.common.networkError),
      },
    );
  return (
    <div className="relative">
      <Button variant="outline" onClick={() => setOpen((v) => !v)} aria-expanded={open} aria-haspopup="menu">
        <Download />
        {kind === 'batch' ? ru.batch.exportAll : ru.chat.export}
      </Button>
      {open && (
        <div
          role="menu"
          className="absolute right-0 z-30 mt-1 flex w-56 flex-col gap-1 rounded-md border-2 border-border bg-background p-1 shadow-lg"
        >
          <Button role="menuitem" variant="ghost" className="justify-start" disabled={exp.isPending} onClick={() => run('docx')}>
            <FileType />
            {ru.chat.exportDocx}
          </Button>
          <Button role="menuitem" variant="ghost" className="justify-start" disabled={exp.isPending} onClick={() => run('txt')}>
            <FileText />
            {ru.chat.exportTxt}
          </Button>
        </div>
      )}
    </div>
  );
}

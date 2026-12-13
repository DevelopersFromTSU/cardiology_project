import { useState } from 'react';
import { BarChart3, ChevronDown, ChevronUp, Clock } from 'lucide-react';
import type { ChatMessage } from '@/api';
import { Button } from '@/components/ui/button';
import { useIsResearcher, useUi } from '@/store/ui';
import { formatInt, formatMs, plural } from '@/lib/format';
import { ru } from '@/i18n/ru';

/** FR-6: свёрнутая строка «1 234 tok · 2,1 с · 8 чанков (3 процитировано) · Подробнее» */
export function MessageMetrics({ m }: { m: ChatMessage }) {
  const researcher = useIsResearcher();
  const setRightTab = useUi((s) => s.setRightTab);
  const setDrawerOpen = useUi((s) => s.setDrawerOpen);
  const [open, setOpen] = useState(false);
  if (!m.timing && !m.usage) return null;

  if (!researcher) {
    return (
      <div className="mt-2 inline-flex items-center gap-2 text-[0.95rem] text-muted-foreground">
        <Clock className="size-4" aria-hidden />
        {ru.chat.responseTime}: {formatMs(m.timing?.totalMs)}
      </div>
    );
  }

  const chunks = m.chunkRefs ?? [];
  const cited = chunks.filter((c) => c.cited).length;
  const t = m.timing;
  const rows: [string, string][] = [
    [ru.metrics.promptTokens, formatInt(m.usage?.promptTokens)],
    [ru.metrics.completionTokens, formatInt(m.usage?.completionTokens)],
    [ru.metrics.totalTokens, formatInt(m.usage?.totalTokens)],
    [ru.metrics.model, m.usage?.model ?? '—'],
    [ru.metrics.ttft, formatMs(t?.ttftMs)],
    [ru.metrics.total, formatMs(t?.totalMs)],
    [ru.metrics.retrieval, formatMs(t?.retrievalMs)],
    [ru.metrics.generation, formatMs(t?.generationMs)],
    [ru.metrics.verification, formatMs(t?.verificationMs)],
    [ru.metrics.chunks, String(chunks.length)],
    [ru.metrics.cited, String(cited)],
  ];

  return (
    <div className="mt-2 text-[0.95rem]">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground">
        <BarChart3 className="size-4" aria-hidden />
        {m.usage && (
          <>
            <span>{formatInt(m.usage.totalTokens)} tok</span>
            <span aria-hidden>·</span>
          </>
        )}
        <span>{formatMs(t?.totalMs)}</span>
        <span aria-hidden>·</span>
        <span>
          {ru.metrics.chunksShort(chunks.length, cited, plural(chunks.length, ['чанк', 'чанка', 'чанков']))}
        </span>
        <Button variant="link" size="sm" className="px-1" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          {open ? <ChevronUp /> : <ChevronDown />}
          {open ? ru.common.less : ru.common.more}
        </Button>
      </div>
      {open && (
        <div className="mt-1 rounded-md border border-border p-2">
          <table className="w-full text-[0.95rem]">
            <tbody>
              {rows.map(([k, v]) => (
                <tr key={k} className="border-b border-muted last:border-0">
                  <th className="py-1 pr-3 text-left font-medium">{k}</th>
                  <td className="py-1 text-right tabular-nums">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Button
            variant="outline"
            size="sm"
            className="mt-2"
            onClick={() => {
              setRightTab('metrics');
              setDrawerOpen(true);
            }}
          >
            <BarChart3 />
            {ru.metrics.tab}
          </Button>
        </div>
      )}
    </div>
  );
}

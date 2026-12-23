import { useEffect, useRef, useState } from 'react';
import { api, type Session } from '@/api';
import type { LogLine } from '@/api/types';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

/**
 * ВРЕМЕННАЯ ЗАМЕНА components/logs/LogsPanel.tsx: тот файл не попал в репозиторий, его скрыло правило «logs/»
 * в .gitignore (коммит 412cf46). Лежит по другому пути, чтобы git не затёр файл автора при смене ветки.
 * Когда автор добавит свой файл — вернуть импорт в ChatPanel.tsx, а этот удалить.
 */
export function LogsPanel({ session }: { session: Session }) {
  const [lines, setLines] = useState<LogLine[]>([]);
  const next = useRef(0);
  useEffect(() => {
    let stop = false;
    next.current = 0;
    setLines([]);
    const load = async () => {
      try {
        const r = await api.getLogs(session.id, next.current);
        if (stop) return;
        next.current = r.next;
        if (r.lines.length) setLines((l) => [...l, ...r.lines]);
      } catch {
        /* повторим при следующем опросе */
      }
    };
    void load();
    const timer = setInterval(load, 3000);
    return () => {
      stop = true;
      clearInterval(timer);
    };
  }, [session.id]);
  return (
    <div className="h-full overflow-y-auto p-3 font-mono text-[0.9rem]" aria-live="polite">
      {lines.length ? lines.map((l) => <p key={l.seq} className={cn('whitespace-pre-wrap', ['WARNING', 'ERROR', 'CRITICAL'].includes(l.level) && 'text-err-fg')}>{new Date(l.ts * 1000).toLocaleTimeString('ru-RU')} {l.msg}</p>) : ru.logs.empty}
    </div>
  );
}

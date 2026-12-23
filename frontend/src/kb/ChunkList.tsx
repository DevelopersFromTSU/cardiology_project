import { useDeferredValue, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { Badge } from '@/components/ui/badge';
import { Input, Select } from '@/components/ui/input';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, type BookInfo, type Chunk } from './api';

const t = kb.book;
const LIMIT = 150;

export function ChunkRow({ c, selected, onOpen }: { c: Chunk; selected?: boolean; onOpen: () => void }) {
  return (
    <li>
      <button type="button" onClick={onOpen} aria-current={selected} className={cn('w-full cursor-pointer rounded-md border-2 border-border p-2 text-left hover:bg-muted', selected && 'border-primary bg-accent')}>
        <span className="flex flex-wrap items-center gap-1.5">
          <span className="font-semibold">{c.id}</span>
          <span className="text-[0.9rem] text-muted-foreground">{t.types[c.type]}{c.object ? ` ${c.object}` : ''}{c.parts && c.parts > 1 ? `, ${t.part} ${c.part} ${t.of} ${c.parts}` : ''}, {kb.page} {c.page}</span>
          {c.needsReview && <Badge variant="warn">{kb.chunk.needsReview}</Badge>}
          {c.review?.status === 'ok' && <Badge variant="ok">{kb.chunk.ok}</Badge>}
          {c.edited && <Badge variant="info">{kb.chunk.edited}</Badge>}
        </span>
        <span className="mt-1 line-clamp-3 text-[0.95rem]">{c.text}</span>
        {c.needsReview && c.reasons[0] && <span className="mt-1 block text-[0.9rem] text-warn-fg">{c.reasons.find((r) => r.level !== 'info')?.text ?? c.reasons[0].text}</span>}
      </button>
    </li>
  );
}

export function ChunkList({ book, reasons, selected, initial, onOpen }: { book: string; reasons: BookInfo['reasons']; selected: string | null; initial: string; onOpen: (c: Chunk) => void }) {
  const [only, setOnly] = useState(initial);
  const [code, setCode] = useState('');
  const [type, setType] = useState('');
  const [q, setQ] = useState('');
  const p = new URLSearchParams(Object.entries({ only, code, type, q: useDeferredValue(q.trim()) }).filter(([, v]) => v)).toString();
  const { data } = useQuery({ queryKey: ['kb', 'chunks', book, p], queryFn: () => get<Chunk[]>(`/books/${book}/chunks?${p}`), placeholderData: keepPreviousData });
  return (
    <>
      <div className="grid grid-cols-2 gap-2">
        <Input className="col-span-2" placeholder={t.find} aria-label={t.find} value={q} onChange={(e) => setQ(e.target.value)} />
        <Select aria-label={t.all} value={only} onChange={(e) => setOnly(e.target.value)}>
          <option value="">{t.all}</option><option value="review">{t.onlyReview}</option><option value="edited">{t.onlyEdited}</option><option value="checked">{t.onlyChecked}</option>
        </Select>
        <Select aria-label={t.anyType} value={type} onChange={(e) => setType(e.target.value)}>
          <option value="">{t.anyType}</option>{Object.entries(t.types).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </Select>
        <Select className="col-span-2" aria-label={t.anyReason} value={code} onChange={(e) => setCode(e.target.value)}>
          <option value="">{t.anyReason}</option>{reasons.map((r) => <option key={r.code} value={r.code}>{r.example.split(':')[0]} ({r.count})</option>)}
        </Select>
      </div>
      <p className="py-2 text-[0.95rem]">{t.found}: {data?.length ?? '…'}{data && data.length > LIMIT && `, ${t.firstOnly} ${LIMIT}`}</p>
      <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto">{data?.slice(0, LIMIT).map((c) => <ChunkRow key={c.id} c={c} selected={c.id === selected} onOpen={() => onOpen(c)} />)}</ul>
    </>
  );
}

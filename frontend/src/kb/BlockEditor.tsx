import { useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import type { Block } from './api';
import { BoxCanvas } from './BoxCanvas';

const t = kb.box;

/** Рамки блоков текста на картинке: то, на чём учится RF-DETR */
export function BlockEditor({ src, size, blocks, onChange, readonly = false, alt, className }: { src: string; size: [number, number]; blocks: Block[]; onChange: (b: Block[]) => void; readonly?: boolean; alt: string; className?: string }) {
  const [sel, setSel] = useState<string | null>(null);
  const [drawing, setDrawing] = useState(false);
  const cur = sel === null ? undefined : blocks[Number(sel)];
  const remove = (i: number) => { onChange(blocks.filter((_, k) => k !== i)); setSel(null); };
  return (
    <div className="space-y-2">
      {!readonly && (
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant={drawing ? 'default' : 'outline'} onClick={() => setDrawing(!drawing)}><Plus />{t.add}</Button>
          <Button size="sm" variant="outline" disabled={!cur} onClick={() => remove(Number(sel))}><Trash2 />{t.del}</Button>
          <Button size="sm" variant="outline" disabled={!cur} onClick={() => onChange(blocks.map((b, i) => (i === Number(sel) ? { ...b, cls: b.cls === 'ignore' ? 'block' : 'ignore' } : b)))}>{cur?.cls === 'ignore' ? t.clsBack : t.cls}</Button>
          <span>{t.count}: {blocks.length}</span>
        </div>
      )}
      <div className={cn('max-h-[65vh] min-h-48 overflow-auto rounded-md border border-border bg-slate-200 p-2', className)}>
        <BoxCanvas
          src={src} size={size} alt={alt} selected={sel} onSelect={setSel} drawing={drawing} onCancelDraw={() => setDrawing(false)}
          shapes={blocks.map((b, i) => ({ id: String(i), box: b.box, color: b.cls === 'ignore' ? '#64748b' : '#15803d', dashed: b.cls === 'ignore', title: b.text ?? t[b.cls], editable: !readonly }))}
          onChange={readonly ? undefined : (id, box) => onChange(blocks.map((b, i) => (i === Number(id) ? { ...b, box } : b)))}
          onDelete={readonly ? undefined : (id) => remove(Number(id))}
          onDraw={(box) => { onChange([...blocks, { box, cls: 'block' }]); setSel(String(blocks.length)); setDrawing(false); }}
        />
      </div>
      {!readonly && <p className="text-[0.9rem] text-muted-foreground">{t.hint}</p>}
    </div>
  );
}

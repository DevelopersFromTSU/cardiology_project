import { useEffect, useRef, useState, type PointerEvent as RPointerEvent } from 'react';
import { cn } from '@/lib/utils';
import type { Box } from './api';

export interface Shape { id: string; box: Box; color: string; fill?: number; dashed?: boolean; label?: string; title?: string; editable?: boolean }

const HANDLES: [string, number, number][] = [
  ['nw', 0, 0], ['n', 0.5, 0], ['ne', 1, 0], ['e', 1, 0.5], ['se', 1, 1], ['s', 0.5, 1], ['sw', 0, 1], ['w', 0, 0.5],
];
type Drag = { mode: 'move' | 'draw' | string; id: string; from: [number, number]; box: Box };

/** Картинка с рамками. Координаты рамок — в единицах size (пункты PDF или точки картинки), размер на экране любой. */
export function BoxCanvas({ src, size, shapes, selected, onSelect, onChange, onDraw, drawing = false, onCancelDraw, onDelete, className, alt }: {
  src: string; size: [number, number]; shapes: Shape[]; selected?: string | null; onSelect?: (id: string | null) => void;
  onChange?: (id: string, box: Box) => void; onDraw?: (box: Box) => void; drawing?: boolean; onCancelDraw?: () => void; onDelete?: (id: string) => void; className?: string; alt: string;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [scale, setScale] = useState(1);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [live, setLive] = useState<Box | null>(null);
  const [w, h] = size;

  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setScale(el.getBoundingClientRect().width / w || 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, [w]);

  useEffect(() => {
    if (!drawing) return;
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && onCancelDraw?.();
    window.addEventListener('keydown', esc);
    return () => window.removeEventListener('keydown', esc);
  }, [drawing, onCancelDraw]);

  const at = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = svg.current!.getBoundingClientRect();
    return [Math.max(0, Math.min(w, ((e.clientX - r.left) / r.width) * w)), Math.max(0, Math.min(h, ((e.clientY - r.top) / r.height) * h))];
  };
  const start = (e: RPointerEvent, mode: string, id: string, box: Box) => {
    e.stopPropagation();
    svg.current!.setPointerCapture(e.pointerId);
    setDrag({ mode, id, from: at(e), box });
    setLive(box);
  };
  const move = (e: RPointerEvent) => {
    if (!drag) return;
    const [x, y] = at(e);
    const [fx, fy] = drag.from;
    let [x0, y0, x1, y1] = drag.box;
    if (drag.mode === 'draw') setLive([Math.min(fx, x), Math.min(fy, y), Math.max(fx, x), Math.max(fy, y)]);
    else if (drag.mode === 'move') {
      const dx = Math.max(-x0, Math.min(w - x1, x - fx));
      const dy = Math.max(-y0, Math.min(h - y1, y - fy));
      setLive([x0 + dx, y0 + dy, x1 + dx, y1 + dy]);
    } else {
      if (drag.mode.includes('w')) x0 = x;
      if (drag.mode.includes('e')) x1 = x;
      if (drag.mode.includes('n')) y0 = y;
      if (drag.mode.includes('s')) y1 = y;
      setLive([Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)]);
    }
  };
  const end = () => {
    if (drag && live) {
      const min = 4 / scale;
      const changed = live.some((v, i) => Math.abs(v - drag.box[i]) > 0.5 / scale);
      if (live[2] - live[0] > min && live[3] - live[1] > min) {
        const r = live.map((v) => Math.round(v * 10) / 10) as Box;
        if (drag.mode === 'draw') onDraw?.(r);
        else if (changed) onChange?.(drag.id, r);
      }
    }
    setDrag(null);
    setLive(null);
  };
  const cur = shapes.find((s) => s.id === selected);
  const key = (e: React.KeyboardEvent) => {
    if (!cur?.editable) return;
    const step = e.shiftKey ? 10 : 1;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (d) {
      e.preventDefault();
      const [x0, y0, x1, y1] = cur.box;
      if (x0 + d[0] >= 0 && x1 + d[0] <= w && y0 + d[1] >= 0 && y1 + d[1] <= h) onChange?.(cur.id, [x0 + d[0], y0 + d[1], x1 + d[0], y1 + d[1]]);
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      onDelete?.(cur.id);
    }
  };
  const px = 1 / scale;

  return (
    <div className={cn('relative select-none bg-white', className)}>
      <img src={src} alt={alt} className="block w-full" draggable={false} style={{ aspectRatio: `${w} / ${h}` }} />
      <svg
        ref={svg}
        viewBox={`0 0 ${w} ${h}`}
        tabIndex={onChange ? 0 : undefined}
        role="group"
        aria-label={alt}
        className={cn('absolute inset-0 h-full w-full touch-none', drawing && 'cursor-crosshair')}
        onKeyDown={key}
        onPointerDown={(e) => {
          if (drawing) {
            const p = at(e);
            start(e, 'draw', '', [p[0], p[1], p[0], p[1]]);
          } else if (e.target === svg.current) onSelect?.(null);
        }}
        onPointerMove={move}
        onPointerUp={end}
        onPointerCancel={end}
      >
        {shapes.map((s, i) => {
          const on = s.id === selected;
          const b = drag && drag.id === s.id && on && live ? live : s.box;
          return (
            <g key={`${s.id}-${i}`}>
              <rect
                x={b[0]} y={b[1]} width={Math.max(0, b[2] - b[0])} height={Math.max(0, b[3] - b[1])}
                fill={s.color} fillOpacity={(s.fill ?? 0.08) + (on ? 0.08 : 0)} stroke={s.color} strokeWidth={(on ? 3 : 1.5) * px}
                strokeDasharray={s.dashed ? `${5 * px} ${4 * px}` : undefined}
                className={cn(!drawing && 'cursor-pointer', on && s.editable && 'cursor-move', drawing && 'pointer-events-none')}
                onPointerDown={(e) => {
                  if (drawing) return;
                  e.stopPropagation();
                  svg.current?.focus({ preventScroll: true });
                  onSelect?.(s.id);
                  if (on && s.editable && onChange) start(e, 'move', s.id, s.box);
                }}
              >
                {s.title && <title>{s.title}</title>}
              </rect>
              {s.label && (
                <text x={b[0] + 3 * px} y={b[1] - 4 * px} fontSize={13 * px} fontWeight={700} fill={s.color} stroke="#fff" strokeWidth={3 * px} paintOrder="stroke" className="pointer-events-none">
                  {s.label}
                </text>
              )}
              {on && s.editable && onChange && !drawing && HANDLES.map(([n, fx, fy]) => (
                <rect
                  key={n} x={b[0] + (b[2] - b[0]) * fx - 5 * px} y={b[1] + (b[3] - b[1]) * fy - 5 * px} width={10 * px} height={10 * px}
                  fill="#fff" stroke={s.color} strokeWidth={2 * px} style={{ cursor: `${n}-resize` }} onPointerDown={(e) => start(e, n, s.id, s.box)}
                />
              ))}
            </g>
          );
        })}
        {drag?.mode === 'draw' && live && (
          <rect x={live[0]} y={live[1]} width={live[2] - live[0]} height={live[3] - live[1]} fill="#1d4ed8" fillOpacity={0.15} stroke="#1d4ed8" strokeWidth={2 * px} />
        )}
      </svg>
    </div>
  );
}

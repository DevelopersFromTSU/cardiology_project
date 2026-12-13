import { useEffect } from 'react';
import { Minus, Plus } from 'lucide-react';
import { useUi, UI_SCALES, UI_SCALE_DEFAULT } from '@/store/ui';
import { ru } from '@/i18n/ru';

/** Применяет выбранный масштаб: все размеры стенда заданы в rem, поэтому достаточно поменять корневой шрифт. */
export function useApplyUiScale() {
  const scale = useUi((s) => s.uiScale);
  useEffect(() => {
    const root = document.documentElement;
    const prev = root.style.fontSize;
    root.style.fontSize = `${scale}%`;
    return () => {
      root.style.fontSize = prev;
    };
  }, [scale]);
}

const btn =
  'inline-flex size-9 items-center justify-center rounded-md hover:bg-slate-200 disabled:pointer-events-none disabled:opacity-40 cursor-pointer [&_svg]:size-4';

export function ScaleControl() {
  const scale = useUi((s) => s.uiScale);
  const setScale = useUi((s) => s.setUiScale);
  const i = UI_SCALES.findIndex((v) => v >= scale);
  const idx = i === -1 ? UI_SCALES.length - 1 : i;
  // в процентах от исходного размера стенда, чтобы 100 % означало «как было»
  const shown = Math.round((scale / UI_SCALE_DEFAULT) * 100);

  return (
    <div role="group" aria-label={ru.layout.scale} className="inline-flex items-center gap-0.5 rounded-lg bg-muted p-1" title={ru.layout.scale}>
      <button type="button" className={btn} onClick={() => setScale(UI_SCALES[Math.max(0, idx - 1)])} disabled={idx === 0} aria-label={ru.layout.scaleDown} title={ru.layout.scaleDown}>
        <Minus />
      </button>
      <button
        type="button"
        onClick={() => setScale(UI_SCALE_DEFAULT)}
        className="min-w-[3.25rem] rounded-md px-1 text-sm font-medium tabular-nums hover:bg-slate-200 cursor-pointer"
        aria-label={`${ru.layout.scale}: ${shown} %. ${ru.layout.scaleReset}`}
        title={ru.layout.scaleReset}
      >
        {shown}%
      </button>
      <button type="button" className={btn} onClick={() => setScale(UI_SCALES[Math.min(UI_SCALES.length - 1, idx + 1)])} disabled={idx === UI_SCALES.length - 1} aria-label={ru.layout.scaleUp} title={ru.layout.scaleUp}>
        <Plus />
      </button>
    </div>
  );
}

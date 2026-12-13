import { useState } from 'react';
import { Cpu, Settings } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Select } from '@/components/ui/input';
import { useLlm, useSetActiveLlm } from '@/hooks/queries';
import { LlmSettingsDialog } from './LlmSettingsDialog';

/** Выбор модели для всего стенда (глобально) + вход в настройку провайдеров */
export function LlmSwitcher() {
  const { data } = useLlm();
  const setActive = useSetActiveLlm();
  const [open, setOpen] = useState(false);

  const flat = (data?.providers ?? []).flatMap((p) => p.models.map((model) => ({ p, model })));
  const idx = flat.findIndex(
    (x) => x.p.id === data?.active?.providerId && x.model === data?.active?.model,
  );
  const current = idx >= 0 ? flat[idx].p : undefined;

  return (
    <div className="flex items-center gap-2">
      <label
        id="llm-label"
        htmlFor="llm-select"
        className="flex items-center gap-1 font-medium max-lg:sr-only"
      >
        <Cpu className="size-5" aria-hidden />
        Модель:
      </label>
      <Select
        id="llm-select"
        className="w-auto max-w-64 max-md:max-w-40"
        value={idx >= 0 ? String(idx) : ''}
        disabled={!data || setActive.isPending || flat.length === 0}
        onChange={(e) => {
          const next = flat[Number(e.target.value)];
          if (next) setActive.mutate({ providerId: next.p.id, model: next.model });
        }}
      >
        {idx < 0 && (
          <option value="">
            {!data ? 'Загрузка…' : flat.length ? 'Не выбрана' : 'Нет моделей'}
          </option>
        )}
        {(data?.providers ?? [])
          .filter((p) => p.models.length > 0)
          .map((p) => (
            <optgroup key={p.id} label={`${p.name} · ${p.cloud ? 'облако' : 'локально'}`}>
              {p.models.map((m) => (
                <option
                  key={m}
                  value={String(flat.findIndex((x) => x.p.id === p.id && x.model === m))}
                >
                  {m}
                </option>
              ))}
            </optgroup>
          ))}
      </Select>
      {current && (
        <Badge variant={current.cloud ? 'warn' : 'ok'} className="max-md:hidden">
          {current.cloud ? 'облако' : 'локально'}
        </Badge>
      )}
      <Button
        variant="outline"
        size="icon"
        title="Модели и провайдеры"
        aria-label="Настроить модели и провайдеров"
        onClick={() => setOpen(true)}
      >
        <Settings />
      </Button>
      <LlmSettingsDialog open={open} onOpenChange={setOpen} />
    </div>
  );
}

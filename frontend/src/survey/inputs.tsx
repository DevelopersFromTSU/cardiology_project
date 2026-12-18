import { useId } from 'react';
import { Check } from 'lucide-react';
import { cn } from '@/lib/utils';
import {
  EXACT,
  PRESSURE_RANGES,
  PULSE_RANGES,
  type PassportValue,
  type PressureValue,
  type PulseValue,
} from './questions';

// Светлая карточка: тёмный текст, зелёный — только акценты (выбор, фокус, кнопки)
export const fieldCls =
  'w-full rounded-lg border-2 border-[#94A3B8] bg-white px-3 py-2 text-lg text-[#1F2937] placeholder:text-slate-500 focus:border-[#047857] focus:outline-none focus:ring-2 focus:ring-[#A7F3D0]';
const labelCls = 'mb-1 block text-lg font-semibold text-[#1F2937]';

/** Вариант ответа: крупная строка с кружком/галочкой, белая при выборе */
export function OptionButton({
  selected,
  onClick,
  children,
  multi,
  role,
}: {
  selected: boolean;
  onClick: () => void;
  children: React.ReactNode;
  multi?: boolean;
  role?: 'radio' | 'checkbox';
}) {
  return (
    <button
      type="button"
      role={role ?? (multi ? 'checkbox' : 'radio')}
      aria-checked={selected}
      onClick={onClick}
      className={cn(
        'flex min-h-14 w-full items-center gap-3 rounded-lg border-2 px-4 py-2 text-left text-lg transition-colors cursor-pointer',
        selected
          ? 'border-[#047857] bg-[#ECFDF5] font-semibold text-[#064E3B]'
          : 'border-[#CBD5E1] bg-white text-[#1F2937] hover:border-[#047857] hover:bg-[#F0FDF4]',
      )}
    >
      <span
        aria-hidden
        className={cn(
          'flex size-7 shrink-0 items-center justify-center border-2',
          multi ? 'rounded-md' : 'rounded-full',
          selected ? 'border-[#047857] bg-[#047857] text-white' : 'border-[#94A3B8] bg-white',
        )}
      >
        {selected && (multi ? <Check className="size-5" /> : <span className="size-3 rounded-full bg-white" />)}
      </span>
      {children}
    </button>
  );
}

export function RadioInput({
  options,
  value,
  onChange,
  label,
}: {
  options: string[];
  value: string | undefined;
  onChange: (v: string) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="grid gap-2">
      {options.map((o) => (
        <OptionButton key={o} selected={value === o} onClick={() => onChange(o)}>
          {o}
        </OptionButton>
      ))}
    </div>
  );
}

export function MultiInput({
  options,
  value,
  onChange,
  exclusive,
  label,
}: {
  options: string[];
  value: string[] | undefined;
  onChange: (v: string[]) => void;
  exclusive?: string;
  label: string;
}) {
  const cur = value ?? [];
  const toggle = (o: string) => {
    if (cur.includes(o)) return onChange(cur.filter((x) => x !== o));
    if (o === exclusive) return onChange([o]);
    onChange([...cur.filter((x) => x !== exclusive), o]);
  };
  return (
    <div role="group" aria-label={label} className="grid gap-2">
      {options.map((o) => (
        <OptionButton key={o} multi selected={cur.includes(o)} onClick={() => toggle(o)}>
          {o}
        </OptionButton>
      ))}
    </div>
  );
}

export function TextInput({
  value,
  onChange,
  label,
}: {
  value: string | undefined;
  onChange: (v: string) => void;
  label: string;
}) {
  return (
    <label className="block">
      <span className="sr-only">{label}</span>
      <textarea
        rows={5}
        autoFocus
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Ваш ответ…"
        className={fieldCls}
      />
    </label>
  );
}

function NumberField({
  label,
  value,
  onChange,
  suffix,
  disabled,
  placeholder,
  autoFocus,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  suffix?: string;
  disabled?: boolean;
  placeholder?: string;
  autoFocus?: boolean;
}) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className={labelCls}>
        {label}
      </label>
      <div className="flex items-center gap-2">
        <input
          id={id}
          inputMode="numeric"
          autoFocus={autoFocus}
          disabled={disabled}
          value={value}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value.replace(/[^\d.,]/g, '').slice(0, 5))}
          className={cn(fieldCls, 'max-w-40 disabled:border-slate-300 disabled:bg-slate-100 disabled:text-slate-500')}
        />
        {suffix && <span className="text-lg text-[#334155]">{suffix}</span>}
      </div>
    </div>
  );
}

const EMPTY_PASSPORT: PassportValue = {
  fio: '',
  age: '',
  height: '',
  weight: '',
  heightUnknown: false,
  weightUnknown: false,
};

/** Небольшой переключатель «Не помню»: легче поля ввода, но с крупной зоной клика */
function UnknownToggle({
  checked,
  onChange,
  what,
  text = 'Не помню',
}: {
  checked: boolean;
  onChange: () => void;
  what: string;
  text?: string;
}) {
  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={checked}
      aria-label={`${what}: ${text.toLowerCase()}`}
      onClick={onChange}
      className={cn(
        'inline-flex min-h-11 items-center gap-2 whitespace-nowrap rounded-md px-2 text-base underline-offset-4 cursor-pointer hover:underline',
        checked ? 'font-semibold text-[#065F46]' : 'text-[#475569]',
      )}
    >
      <span
        aria-hidden
        className={cn(
          'flex size-5 shrink-0 items-center justify-center rounded border-2',
          checked ? 'border-[#047857] bg-[#047857] text-white' : 'border-[#94A3B8] bg-white',
        )}
      >
        {checked && <Check className="size-4" />}
      </span>
      {text}
    </button>
  );
}

/** Строка «название | число | бегунок | не помню». На телефоне ячейки встают друг под другом. */
function MeasureRow({
  label,
  unit,
  value,
  onChange,
  min,
  max,
  unknown,
  onUnknown,
}: {
  label: string;
  unit: string;
  value: string;
  onChange: (v: string) => void;
  min: number;
  max: number;
  unknown?: boolean;
  onUnknown?: () => void;
}) {
  const id = useId();
  const num = Number(value.replace(',', '.'));
  const has = value.trim() !== '' && Number.isFinite(num);
  const sliderVal = has ? Math.min(max, Math.max(min, Math.round(num))) : Math.round((min + max) / 2);
  const disabled = !!unknown;
  return (
    <div className="grid grid-cols-[1fr_auto] items-center gap-x-4 gap-y-2 border-t border-[#E5E7EB] py-3 first:border-t-0 sm:grid-cols-[7rem_14rem_minmax(8rem,1fr)_8.5rem]">
      <label htmlFor={id} className="text-lg font-semibold text-[#1F2937]">
        {label}
      </label>
      <div className="flex items-center gap-2 max-sm:col-start-1 max-sm:row-start-2">
        <input
          id={id}
          inputMode="numeric"
          disabled={disabled}
          value={disabled ? '' : value}
          placeholder={disabled ? '—' : ''}
          onChange={(e) => onChange(e.target.value.replace(/[^\d.,]/g, '').slice(0, 5))}
          className={cn(fieldCls, 'w-28 disabled:border-slate-300 disabled:bg-slate-100 disabled:text-slate-500')}
        />
        <span className={cn('text-lg', disabled ? 'text-slate-400' : 'text-[#334155]')}>{unit}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={1}
        disabled={disabled}
        value={sliderVal}
        onChange={(e) => onChange(e.target.value)}
        // клик по бегунку без сдвига (значение посередине) тоже должен записать число
        onPointerUp={(e) => !has && onChange((e.target as HTMLInputElement).value)}
        aria-label={`${label}, бегунок`}
        aria-valuetext={has ? `${sliderVal} ${unit}` : 'не выбрано'}
        className={cn(
          'h-11 w-full cursor-pointer accent-[#047857] disabled:cursor-not-allowed disabled:opacity-40 max-sm:col-span-2',
          !has && !disabled && 'opacity-50',
        )}
      />
      <div className="max-sm:col-start-2 max-sm:row-start-1 max-sm:justify-self-end">
        {onUnknown ? <UnknownToggle checked={disabled} onChange={onUnknown} what={label} /> : null}
      </div>
    </div>
  );
}

export function PassportInput({
  value,
  onChange,
}: {
  value: PassportValue | undefined;
  onChange: (v: PassportValue) => void;
}) {
  const v = value ?? EMPTY_PASSPORT;
  const set = (patch: Partial<PassportValue>) => onChange({ ...v, ...patch });
  const fioId = useId();
  return (
    <div className="grid gap-5">
      <div>
        <label htmlFor={fioId} className={labelCls}>
          ФИО
        </label>
        <input id={fioId} autoFocus value={v.fio} onChange={(e) => set({ fio: e.target.value })} className={fieldCls} />
      </div>
      <div className="rounded-xl border-2 border-[#E5E7EB] px-4">
        <MeasureRow label="Возраст" unit="лет" min={18} max={100} value={v.age} onChange={(age) => set({ age })} />
        <MeasureRow
          label="Рост"
          unit="см"
          min={130}
          max={210}
          value={v.height}
          onChange={(height) => set({ height })}
          unknown={v.heightUnknown}
          onUnknown={() => set({ heightUnknown: !v.heightUnknown, height: '' })}
        />
        <MeasureRow
          label="Вес"
          unit="кг"
          min={40}
          max={180}
          value={v.weight}
          onChange={(weight) => set({ weight })}
          unknown={v.weightUnknown}
          onUnknown={() => set({ weightUnknown: !v.weightUnknown, weight: '' })}
        />
      </div>
      <p className="text-base text-[#475569]">Число можно ввести вручную или выставить бегунком.</p>
    </div>
  );
}

const PRESSURE_UNKNOWN = PRESSURE_RANGES[PRESSURE_RANGES.length - 1];

/** Давление: две строки «верхнее / нижнее» — поле и бегунок, плюс «Не знаю, не измеряю» на весь вопрос */
export function PressureInput({
  value,
  onChange,
  label,
}: {
  value: PressureValue | undefined;
  onChange: (v: PressureValue) => void;
  label: string;
}) {
  const v = value ?? { choice: null, sys: '', dia: '' };
  const unknown = v.choice === PRESSURE_UNKNOWN;
  // старые ответы «диапазоном» (из сохранённого черновика анкеты) показываем как пустые поля
  const exact = v.choice === EXACT;
  const sys = exact ? v.sys : '';
  const dia = exact ? v.dia : '';
  return (
    <div role="group" aria-label={label} className="grid gap-3">
      <div className="rounded-xl border-2 border-[#E5E7EB] px-4">
        <MeasureRow
          label="Верхнее"
          unit="мм рт. ст."
          min={80}
          max={240}
          value={sys}
          unknown={unknown}
          onChange={(x) => onChange({ choice: EXACT, sys: x, dia })}
        />
        <MeasureRow
          label="Нижнее"
          unit="мм рт. ст."
          min={40}
          max={140}
          value={dia}
          unknown={unknown}
          onChange={(x) => onChange({ choice: EXACT, sys, dia: x })}
        />
      </div>
      <div>
        <UnknownToggle
          checked={unknown}
          what={label}
          text="Не знаю, не измеряю"
          onChange={() => onChange(unknown ? { choice: null, sys: '', dia: '' } : { choice: PRESSURE_UNKNOWN, sys: '', dia: '' })}
        />
      </div>
    </div>
  );
}

/** Пульс: диапазоны → последним «указать точно» */
export function PulseInput({
  value,
  onChange,
  label,
}: {
  value: PulseValue | undefined;
  onChange: (v: PulseValue) => void;
  label: string;
}) {
  const v = value ?? { choice: null, exact: '' };
  return (
    <div className="grid gap-2">
      <p className="text-lg text-[#334155]">Выберите диапазон (ударов в минуту):</p>
      <div role="radiogroup" aria-label={label} className="grid gap-2 sm:grid-cols-2">
        {PULSE_RANGES.map((r) => (
          <OptionButton key={r} selected={v.choice === r} onClick={() => onChange({ ...v, choice: r })}>
            {r}
          </OptionButton>
        ))}
        <OptionButton selected={v.choice === EXACT} onClick={() => onChange({ ...v, choice: EXACT })}>
          Указать точное значение
        </OptionButton>
      </div>
      {v.choice === EXACT && (
        <div className="mt-3 rounded-lg border-2 border-[#CBD5E1] bg-[#F8FAFC] p-4">
          <NumberField
            label="Пульс"
            autoFocus
            value={v.exact}
            suffix="уд/мин"
            onChange={(exact) => onChange({ ...v, exact })}
          />
        </div>
      )}
    </div>
  );
}

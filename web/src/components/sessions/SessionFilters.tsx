import { Search } from 'lucide-react';
import { Input, Select } from '@/components/ui/input';
import type { SessionListParams, SessionStatus } from '@/api';
import { ru } from '@/i18n/ru';

export function SessionFilters({
  value,
  onChange,
  compact,
}: {
  value: SessionListParams;
  onChange: (v: SessionListParams) => void;
  compact?: boolean;
}) {
  return (
    <div className={compact ? 'space-y-2' : 'grid items-end gap-3 md:grid-cols-[1fr_200px_200px]'}>
      <label className="relative block">
        <span className="sr-only">{ru.sessions.search}</span>
        <Search className="pointer-events-none absolute left-3 top-1/2 size-5 -translate-y-1/2" aria-hidden />
        <Input
          type="search"
          placeholder={ru.sessions.search}
          className="pl-10"
          value={value.q ?? ''}
          onChange={(e) => onChange({ ...value, q: e.target.value })}
        />
      </label>
      <div className={compact ? 'grid grid-cols-2 gap-2' : 'contents'}>
        <label className="block">
          <span className="mb-1 block font-medium">{ru.sessions.statusFilter}</span>
          <Select
            value={value.status ?? ''}
            onChange={(e) =>
              onChange({ ...value, status: (e.target.value || undefined) as SessionStatus | undefined })
            }
          >
            <option value="">{ru.sessions.allStatuses}</option>
            {(Object.keys(ru.status) as SessionStatus[]).map((s) => (
              <option key={s} value={s}>
                {ru.status[s]}
              </option>
            ))}
          </Select>
        </label>
        <label className="block">
          <span className="mb-1 block font-medium">{ru.sessions.dateFilter}</span>
          <Input
            type="date"
            value={value.from?.slice(0, 10) ?? ''}
            onChange={(e) =>
              onChange({
                ...value,
                from: e.target.value ? new Date(e.target.value).toISOString() : undefined,
              })
            }
          />
        </label>
      </div>
    </div>
  );
}

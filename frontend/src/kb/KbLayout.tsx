import { NavLink, Navigate, Route, Routes } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Input } from '@/components/ui/input';
import { kb } from '@/i18n/kb';
import { cn } from '@/lib/utils';
import { get, useAuthor } from './api';
import { BooksPage } from './BooksPage';
import { BookPage } from './BookPage';
import { DatasetPage } from './DatasetPage';
import { MetricsPage } from './MetricsPage';
import { SearchPage } from './SearchPage';
import { SettingsPage } from './SettingsPage';

const NAV = [['books', kb.nav.books], ['search', kb.nav.search], ['dataset', kb.nav.dataset], ['metrics', kb.nav.metrics], ['settings', kb.nav.settings]] as const;

export default function KbLayout() {
  const { author, setAuthor } = useAuthor();
  const health = useQuery({ queryKey: ['kb-health'], queryFn: () => get<{ qdrant: boolean }>('/health'), refetchInterval: 30_000, retry: false });
  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-border bg-muted px-4 py-2">
        <nav aria-label={kb.title} className="flex flex-1 flex-wrap gap-1">
          {NAV.map(([to, label]) => (
            <NavLink key={to} to={`/kb/${to}`} className={({ isActive }) => cn('inline-flex min-h-11 items-center rounded-md px-3 font-medium hover:bg-slate-200', isActive && 'bg-background font-semibold text-primary shadow')}>
              {label}
            </NavLink>
          ))}
        </nav>
        <label className="flex items-center gap-2" title={kb.authorHint}>
          <span className="whitespace-nowrap font-medium">{kb.author}</span>
          <Input id="kb-author" className="w-44" maxLength={60} value={author} onChange={(e) => setAuthor(e.target.value)} />
        </label>
      </div>
      {health.isError && <p role="alert" className="border-b border-err bg-err-bg px-4 py-2 text-err-fg">{kb.down}. {health.error.message}</p>}
      {health.data && !health.data.qdrant && <p role="alert" className="border-b border-warn bg-warn-bg px-4 py-2 text-warn-fg">{kb.noQdrant}</p>}
      <div className="min-h-0 flex-1">
        <Routes>
          <Route path="books" element={<BooksPage />} />
          <Route path="books/:id" element={<BookPage />} />
          <Route path="search" element={<SearchPage />} />
          <Route path="dataset" element={<DatasetPage />} />
          <Route path="metrics" element={<MetricsPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/kb/books" replace />} />
        </Routes>
      </div>
    </div>
  );
}

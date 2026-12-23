import { lazy, Suspense, useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { MutationCache, QueryCache, QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Toaster, toast } from 'sonner';
import { AppHeader } from '@/components/layout/AppHeader';
import { useApplyUiScale } from '@/components/layout/ScaleControl';
import { SessionsList } from '@/pages/SessionsList';
import { SessionView } from '@/pages/SessionView';
import { BatchView } from '@/pages/BatchView';
import { SurveyPage } from '@/survey/SurveyPage';
import { HttpError } from '@/api';
import { useUi } from '@/store/ui';
import { ru } from '@/i18n/ru';

/** База знаний: книги, разметка, метрики поиска. Грузится отдельно — врачу на стенде она не нужна */
const KbLayout = lazy(() => import('@/kb/KbLayout'));

const notify = (e: unknown) => {
  if (e instanceof HttpError && e.status === 404) return; // «не найдено» показывается на экране
  toast.error(e instanceof HttpError ? e.message : ru.common.networkError);
};

const queryClient = new QueryClient({
  queryCache: new QueryCache({ onError: notify }),
  mutationCache: new MutationCache({ onError: notify }),
  defaultOptions: { queries: { staleTime: 5_000, refetchOnWindowFocus: false } },
});

let restored = false;
/** FR-7: при перезагрузке на «/» открываем последнюю сессию (один раз за загрузку страницы) */
function RestoreLastSession() {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const last = useUi((s) => s.lastSessionId);
  useEffect(() => {
    if (restored) return;
    restored = true;
    if (pathname === '/' && last) navigate(`/sessions/${last}`, { replace: true });
  }, [pathname, last, navigate]);
  return null;
}

function StandLayout() {
  useApplyUiScale();
  return (
    <div className="flex h-dvh flex-col">
      <AppHeader />
      <div className="min-h-0 flex-1">
        <Routes>
          <Route path="/" element={<SessionsList />} />
          <Route path="/sessions/:id" element={<SessionView />} />
          <Route path="/batches/:id" element={<BatchView />} />
          <Route path="/kb/*" element={<Suspense fallback={<p className="p-6">{ru.common.loading}</p>}><KbLayout /></Suspense>} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <RestoreLastSession />
        <Routes>
          {/* Анкета для пациента — отдельная страница, без интерфейса врача */}
          <Route path="/survey" element={<SurveyPage />} />
          <Route path="*" element={<StandLayout />} />
        </Routes>
      </BrowserRouter>
      <Toaster position="top-center" richColors closeButton toastOptions={{ style: { fontSize: '1rem' } }} />
    </QueryClientProvider>
  );
}

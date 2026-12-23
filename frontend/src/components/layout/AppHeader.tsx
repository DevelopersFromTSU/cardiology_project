import { Link } from 'react-router-dom';
import { HeartPulse, FlaskConical, Stethoscope, ClipboardPen, LibraryBig } from 'lucide-react';
import { USE_MOCKS } from '@/api';
import { Badge } from '@/components/ui/badge';
import { LlmSwitcher } from '@/components/layout/LlmSwitcher';
import { ScaleControl } from '@/components/layout/ScaleControl';
import { Button } from '@/components/ui/button';
import { useUi } from '@/store/ui';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export function AppHeader() {
  const role = useUi((s) => s.role);
  const setRole = useUi((s) => s.setRole);
  return (
    <header className="flex flex-wrap items-center gap-3 border-b-2 border-border bg-background px-4 py-2">
      <Link to="/" className="flex items-center gap-2 rounded-md hover:underline">
        <HeartPulse className="size-7 text-destructive" aria-hidden />
        <span className="flex flex-col leading-tight">
          <span className="text-lg font-bold max-md:text-base">{ru.app.title}</span>
          <span className="text-[0.9rem] text-muted-foreground max-md:hidden">{ru.app.subtitle}</span>
        </span>
      </Link>
      {USE_MOCKS && <Badge variant="warn">Мок-режим<span className="max-md:hidden">: демо-данные</span></Badge>}
      <div className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-2">
        <Button variant="outline" size="sm" asChild>
          <a href="/survey" target="_blank" rel="noopener" title={ru.layout.surveyHint}>
            <ClipboardPen />
            <span className="min-[1700px]:hidden">{ru.layout.surveyShort}</span>
            <span className="max-[1699px]:hidden">{ru.layout.survey}</span>
          </a>
        </Button>
        <Button variant="outline" size="sm" asChild>
          <Link to="/kb/books">
            <LibraryBig />
            {ru.layout.kb}
          </Link>
        </Button>
        <LlmSwitcher />
        <span id="role-label" className="font-medium max-sm:sr-only">
          {ru.role.label}:
        </span>
        <div role="radiogroup" aria-labelledby="role-label" className="inline-flex gap-1 rounded-lg bg-muted p-1" title={ru.role.hint}>
          {(
            [
              ['doctor', <Stethoscope key="d" />, ru.role.doctor],
              ['researcher', <FlaskConical key="r" />, ru.role.researcher],
            ] as const
          ).map(([value, icon, label]) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={role === value}
              onClick={() => setRole(value)}
              className={cn(
                'inline-flex min-h-11 items-center gap-2 rounded-md px-3 font-medium [&_svg]:size-5 cursor-pointer',
                role === value ? 'bg-primary text-primary-foreground shadow' : 'hover:bg-slate-200',
              )}
            >
              {icon}
              {label}
            </button>
          ))}
        </div>
        <ScaleControl />
      </div>
    </header>
  );
}

import type { ReactNode } from 'react';

export function EmptyState({
  icon,
  title,
  hint,
  action,
}: {
  icon?: ReactNode;
  title: string;
  hint?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 px-6 py-10 text-center">
      {icon && <div className="text-primary [&_svg]:size-10">{icon}</div>}
      <p className="text-lg font-semibold">{title}</p>
      {hint && <p className="max-w-md text-base text-muted-foreground">{hint}</p>}
      {action}
    </div>
  );
}

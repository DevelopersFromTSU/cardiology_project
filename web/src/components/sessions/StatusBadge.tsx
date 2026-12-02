import { AlertCircle, CheckCircle2, CircleDashed, Loader2 } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import type { FileStatus, SessionStatus } from '@/api';
import { ru } from '@/i18n/ru';

export function SessionStatusBadge({ status }: { status: SessionStatus }) {
  const map = {
    created: { v: 'neutral', icon: <CircleDashed /> },
    processing: { v: 'warn', icon: <Loader2 className="animate-spin" /> },
    ready: { v: 'ok', icon: <CheckCircle2 /> },
    error: { v: 'err', icon: <AlertCircle /> },
  } as const;
  const m = map[status];
  return (
    <Badge variant={m.v}>
      {m.icon}
      {ru.status[status]}
    </Badge>
  );
}

export function FileStatusBadge({ status }: { status: FileStatus }) {
  const v =
    status === 'ready' ? 'ok' : status === 'error' ? 'err' : status === 'pending' ? 'neutral' : 'warn';
  const icon =
    status === 'ready' ? (
      <CheckCircle2 />
    ) : status === 'error' ? (
      <AlertCircle />
    ) : status === 'pending' ? (
      <CircleDashed />
    ) : (
      <Loader2 className="animate-spin" />
    );
  return (
    <Badge variant={v}>
      {icon}
      {ru.fileStatus[status]}
    </Badge>
  );
}

import { useState, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { Check, Pencil, Trash2, X } from 'lucide-react';
import type { Session } from '@/api';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { SessionStatusBadge } from './StatusBadge';
import { FileProgressList } from './FileProgressList';
import { useDeleteSession, useRenameSession } from '@/hooks/queries';
import { useUi } from '@/store/ui';
import { formatDateTime } from '@/lib/format';
import { ru } from '@/i18n/ru';

export function SessionHeader({ session, actions }: { session: Session; actions?: ReactNode }) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(session.title);
  const [confirm, setConfirm] = useState(false);
  const rename = useRenameSession();
  const del = useDeleteSession();
  const navigate = useNavigate();
  const setLast = useUi((s) => s.setLastSession);

  const save = () => {
    const t = title.trim();
    if (t && t !== session.title) rename.mutate({ id: session.id, title: t });
    setEditing(false);
  };

  return (
    <div className="space-y-2 border-b border-border p-3">
      <div className="flex flex-wrap items-center gap-2">
        {editing ? (
          <form
            className="flex flex-1 flex-wrap items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              save();
            }}
          >
            <label className="min-w-48 flex-1">
              <span className="sr-only">{ru.common.rename}</span>
              <Input
                autoFocus
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                onKeyDown={(e) => e.key === 'Escape' && setEditing(false)}
              />
            </label>
            <Button type="submit" size="sm">
              <Check />
              {ru.common.save}
            </Button>
            <Button variant="outline" size="sm" onClick={() => setEditing(false)}>
              <X />
              {ru.common.cancel}
            </Button>
          </form>
        ) : (
          <>
            <h1 className="w-full break-words text-xl font-bold">{session.title}</h1>
            <SessionStatusBadge status={session.status} />
            <span className="mr-auto text-muted-foreground">
              {ru.sessions.created}: {formatDateTime(session.createdAt)}
            </span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                setTitle(session.title);
                setEditing(true);
              }}
            >
              <Pencil />
              {ru.common.rename}
            </Button>
            <Button variant="ghost" size="sm" className="text-destructive" onClick={() => setConfirm(true)}>
              <Trash2 />
              {ru.common.delete}
            </Button>
            {actions}
          </>
        )}
      </div>
      <FileProgressList sessionId={session.id} files={session.files} />

      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent className="max-w-md">
          <DialogTitle>{ru.sessions.deleteConfirmTitle}</DialogTitle>
          <DialogDescription>
            «{session.title}». {ru.sessions.deleteConfirmText}
          </DialogDescription>
          <div className="mt-5 flex justify-end gap-2">
            <Button variant="outline" onClick={() => setConfirm(false)}>
              {ru.common.cancel}
            </Button>
            <Button
              variant="destructive"
              disabled={del.isPending}
              onClick={() =>
                del.mutate(session.id, {
                  onSuccess: () => {
                    setConfirm(false);
                    setLast(null);
                    navigate('/');
                  },
                })
              }
            >
              <Trash2 />
              {ru.common.delete}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

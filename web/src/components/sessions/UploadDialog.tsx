import { useRef, useState, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { FileUp, Files, Trash2, Upload } from 'lucide-react';
import { toast } from 'sonner';
import { api, USE_MOCKS } from '@/api';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { ACCEPT, MAX_FILE_MB, validateFile } from '@/lib/files';
import { formatBytes } from '@/lib/format';
import { cn } from '@/lib/utils';
import { ru } from '@/i18n/ru';

export type UploadKind = 'single' | 'batch';

export function UploadDialog({
  kind,
  open,
  onOpenChange,
}: {
  kind: UploadKind;
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const [files, setFiles] = useState<File[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();
  const qc = useQueryClient();

  const add = (list: FileList | File[]) => {
    const ok: File[] = [];
    const errs: string[] = [];
    Array.from(list).forEach((f) => {
      const e = validateFile(f);
      if (e) errs.push(e);
      else ok.push(f);
    });
    setFiles((prev) => [...prev, ...ok]);
    setErrors(errs);
  };

  const reset = () => {
    setFiles([]);
    setErrors([]);
    setBusy(false);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    add(e.dataTransfer.files);
  };

  const submit = async () => {
    setBusy(true);
    try {
      if (kind === 'single') {
        const s = await api.createSession();
        if (files.length) await api.uploadFiles(s.id, files);
        await qc.invalidateQueries({ queryKey: ['sessions'] });
        onOpenChange(false);
        reset();
        navigate(`/sessions/${s.id}`);
      } else {
        const res = await api.createBatch(files);
        await qc.invalidateQueries({ queryKey: ['sessions'] });
        onOpenChange(false);
        reset();
        navigate(`/batches/${res.batchId}`);
      }
    } catch (e) {
      setBusy(false);
      toast.error(e instanceof Error ? e.message : ru.common.networkError);
    }
  };

  const single = kind === 'single';

  return (
    <Dialog
      open={open}
      onOpenChange={(v) => {
        if (!v) reset();
        onOpenChange(v);
      }}
    >
      <DialogContent>
        <DialogTitle>{single ? ru.upload.titleSingle : ru.upload.titleBatch}</DialogTitle>
        <DialogDescription>{single ? ru.upload.descSingle : ru.upload.descBatch}</DialogDescription>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={onDrop}
          className={cn(
            'mt-4 flex flex-col items-center gap-2 rounded-lg border-2 border-dashed p-6 text-center',
            drag ? 'border-primary bg-accent' : 'border-border',
          )}
        >
          <FileUp className="size-10 text-primary" aria-hidden />
          <p className="text-lg font-semibold">{ru.upload.drop}</p>
          <p>{ru.upload.or}</p>
          <Button variant="outline" onClick={() => inputRef.current?.click()}>
            <Files />
            {ru.upload.choose}
          </Button>
          <p className="text-muted-foreground">{ru.upload.formats(MAX_FILE_MB)}</p>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPT}
            className="sr-only"
            onChange={(e) => {
              if (e.target.files) add(e.target.files);
              e.target.value = '';
            }}
          />
          {USE_MOCKS && !single && (
            <Button
              variant="link"
              onClick={() => import('@/mocks/fixtures').then((m) => add(m.demoBatchFiles()))}
            >
              Подставить 10 демо-анкет (мок-режим)
            </Button>
          )}
        </div>

        {errors.length > 0 && (
          <ul className="mt-3 space-y-1 rounded-md border border-err bg-err-bg p-3 text-err-fg" role="alert">
            {errors.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
        )}

        {files.length > 0 && (
          <ul className="mt-3 max-h-64 space-y-1 overflow-y-auto">
            {files.map((f, i) => (
              <li
                key={`${f.name}-${i}`}
                className="flex items-center gap-2 rounded-md border border-border px-2 py-1"
              >
                {single && (
                  <span className="font-semibold">
                    {i === 0 ? ru.upload.questionnaire : ru.upload.extra}:
                  </span>
                )}
                <span className="min-w-0 flex-1 truncate">{f.name}</span>
                <span className="text-muted-foreground">{formatBytes(f.size)}</span>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setFiles((p) => p.filter((_, j) => j !== i))}
                >
                  <Trash2 />
                  {ru.upload.remove}
                </Button>
              </li>
            ))}
          </ul>
        )}

        <div className="mt-5 flex flex-wrap justify-end gap-2">
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {ru.common.cancel}
          </Button>
          {single ? (
            <Button onClick={submit} disabled={busy}>
              <Upload />
              {files.length ? ru.upload.startSingle : ru.upload.startEmpty}
            </Button>
          ) : (
            <Button onClick={submit} disabled={busy || files.length === 0}>
              <Upload />
              {ru.upload.startBatch(files.length)}
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

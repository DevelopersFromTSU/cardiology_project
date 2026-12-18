import { useState } from 'react';
import {
  CheckCircle2,
  Cloud,
  HardDrive,
  KeyRound,
  Loader2,
  Pencil,
  Plus,
  Trash2,
  XCircle,
} from 'lucide-react';
import type { LlmKind, LlmProvider, LlmProviderInput, LlmTestResult } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from '@/components/ui/dialog';
import { Input, Select } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import {
  useDeleteLlmProvider,
  useLlm,
  useSaveLlmProvider,
  useSetActiveLlm,
  useTestLlm,
} from '@/hooks/queries';
import { ru } from '@/i18n/ru';

const KIND_LABEL: Record<LlmKind, string> = {
  yandex: 'YandexGPT',
  qwen: 'Qwen Cloud',
  gemini: 'Google Gemini',
  gigachat: 'GigaChat',
  openai: 'Свой сервер (OpenAI-совместимый)',
};

const MODEL_HINT: Record<LlmKind, string> = {
  yandex:
    'Короткое имя, например yandexgpt-lite/latest (ID каталога подставится сам), или полный адрес gpt://…',
  qwen: 'Например qwen3.8-27b',
  gemini: 'Например gemini-2.5-flash',
  gigachat: 'Например GigaChat-2-Pro',
  openai: 'Имя модели так, как её называет сервер, например qwen3.8-27b-q4km',
};

const KEY_LABEL: Record<LlmKind, string> = {
  yandex: 'API-ключ',
  qwen: 'API-ключ',
  gemini: 'API-ключ',
  gigachat: 'Ключ авторизации (строка Base64 из личного кабинета)',
  openai: 'API-ключ (если сервер без ключа — оставьте пустым)',
};

const empty = (kind: LlmKind): LlmProviderInput => ({
  name: '',
  kind,
  apiKey: '',
  baseUrl: '',
  folderId: '',
  scope: '',
  caBundle: '',
  verifySsl: true,
  cloud: false,
  models: [],
});

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="grid gap-1">
      <span className="font-medium">{label}</span>
      {children}
      {hint && <span className="text-sm text-muted-foreground">{hint}</span>}
    </label>
  );
}

type Editing = {
  id?: string;
  input: LlmProviderInput;
  modelsText: string;
  hasKey: boolean;
  keyHint: string;
} | null;

export function LlmSettingsDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (v: boolean) => void;
}) {
  const { data } = useLlm();
  const setActive = useSetActiveLlm();
  const save = useSaveLlmProvider();
  const del = useDeleteLlmProvider();
  const test = useTestLlm();

  const [editing, setEditing] = useState<Editing>(null);
  const [confirmDel, setConfirmDel] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, LlmTestResult | 'run'>>({});

  const close = (v: boolean) => {
    if (!v) {
      setEditing(null);
      setConfirmDel(null);
    }
    onOpenChange(v);
  };

  const startNew = () =>
    setEditing({
      input: empty('openai'),
      modelsText: '',
      hasKey: false,
      keyHint: '',
    });
  const startEdit = (p: LlmProvider) =>
    setEditing({
      id: p.id,
      input: {
        name: p.name,
        kind: p.kind,
        apiKey: '',
        baseUrl: p.baseUrl,
        folderId: p.folderId,
        scope: p.scope,
        caBundle: p.caBundle,
        verifySsl: p.verifySsl,
        cloud: p.cloud,
        models: p.models,
      },
      modelsText: p.models.join('\n'),
      hasKey: p.hasKey,
      keyHint: p.keyHint,
    });

  const runTest = (p: LlmProvider, model: string) => {
    const key = `${p.id}::${model}`;
    setResults((r) => ({ ...r, [key]: 'run' }));
    test.mutate(
      { id: p.id, model },
      {
        onSuccess: (res) => setResults((r) => ({ ...r, [key]: res })),
        onError: (e) =>
          setResults((r) => ({
            ...r,
            [key]: { ok: false, error: e.message || ru.common.networkError },
          })),
      },
    );
  };

  const submit = () => {
    if (!editing) return;
    const input = {
      ...editing.input,
      models: editing.modelsText
        .split('\n')
        .map((m) => m.trim())
        .filter(Boolean),
    };
    save.mutate({ id: editing.id, input }, { onSuccess: () => setEditing(null) });
  };

  const f = editing?.input;
  const patch = (p: Partial<LlmProviderInput>) =>
    setEditing((e) => (e ? { ...e, input: { ...e.input, ...p } } : e));

  return (
    <Dialog open={open} onOpenChange={close}>
      <DialogContent className="max-w-3xl">
        <DialogTitle>
          {editing
            ? editing.id
              ? 'Изменить провайдера'
              : 'Новый провайдер'
            : 'Модели и провайдеры'}
        </DialogTitle>
        <DialogDescription>
          {editing
            ? 'Ключ хранится на сервере и больше нигде не показывается.'
            : 'Выбранная модель действует на весь стенд сразу. Ключи хранятся на сервере и в интерфейсе не показываются.'}
        </DialogDescription>

        {!editing && (
          <div className="mt-4 grid gap-4">
            {data?.providers.length === 0 && <p>Провайдеров пока нет. Добавьте первого.</p>}
            {data?.providers.map((p) => (
              <section key={p.id} className="rounded-lg border-2 border-border p-3">
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-lg font-bold">{p.name}</h3>
                  <Badge variant={p.cloud ? 'warn' : 'ok'}>
                    {p.cloud ? <Cloud /> : <HardDrive />}
                    {p.cloud ? 'облако' : 'локально'}
                  </Badge>
                  <Badge>{KIND_LABEL[p.kind]}</Badge>
                  <Badge variant={p.hasKey ? 'neutral' : 'info'}>
                    <KeyRound />
                    {p.hasKey ? p.keyHint || 'ключ задан' : 'без ключа'}
                  </Badge>
                  <span className="ml-auto flex gap-2">
                    <Button variant="outline" size="sm" onClick={() => startEdit(p)}>
                      <Pencil />
                      Изменить
                    </Button>
                    {confirmDel === p.id ? (
                      <>
                        <Button
                          variant="destructive"
                          size="sm"
                          disabled={del.isPending}
                          onClick={() =>
                            del.mutate(p.id, {
                              onSuccess: () => setConfirmDel(null),
                            })
                          }
                        >
                          Удалить насовсем
                        </Button>
                        <Button variant="ghost" size="sm" onClick={() => setConfirmDel(null)}>
                          {ru.common.cancel}
                        </Button>
                      </>
                    ) : (
                      <Button
                        variant="outline"
                        size="sm"
                        aria-label={`Удалить ${p.name}`}
                        onClick={() => setConfirmDel(p.id)}
                      >
                        <Trash2 />
                      </Button>
                    )}
                  </span>
                </div>
                {p.models.length === 0 && (
                  <p className="mt-2 text-muted-foreground">
                    Моделей нет — добавьте через «Изменить».
                  </p>
                )}
                <ul className="mt-2 grid gap-1">
                  {p.models.map((m) => {
                    const isActive = data.active?.providerId === p.id && data.active.model === m;
                    const res = results[`${p.id}::${m}`];
                    return (
                      <li
                        key={m}
                        className="flex flex-wrap items-center gap-2 rounded-md bg-muted px-2 py-1"
                      >
                        <code className="break-all text-base">{m}</code>
                        {isActive && <Badge variant="info">используется</Badge>}
                        <span className="ml-auto flex items-center gap-2">
                          {res === 'run' && (
                            <Loader2 className="size-5 animate-spin" aria-label="Проверяем" />
                          )}
                          {res && res !== 'run' && (
                            <span className={res.ok ? 'text-ok-fg' : 'text-err-fg'} role="status">
                              {res.ok ? (
                                <span className="inline-flex items-center gap-1">
                                  <CheckCircle2 className="size-5" />
                                  отвечает, {((res.ms ?? 0) / 1000).toFixed(1)} с
                                </span>
                              ) : (
                                <span className="inline-flex items-center gap-1 break-all">
                                  <XCircle className="size-5 shrink-0" />
                                  {res.error}
                                </span>
                              )}
                            </span>
                          )}
                          <Button
                            variant="outline"
                            size="sm"
                            disabled={res === 'run'}
                            onClick={() => runTest(p, m)}
                          >
                            Проверить
                          </Button>
                          {!isActive && (
                            <Button
                              size="sm"
                              disabled={setActive.isPending}
                              onClick={() => setActive.mutate({ providerId: p.id, model: m })}
                            >
                              Использовать
                            </Button>
                          )}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </section>
            ))}
            <div>
              <Button onClick={startNew}>
                <Plus />
                Добавить провайдера
              </Button>
            </div>
          </div>
        )}

        {editing && f && (
          <form
            className="mt-4 grid gap-3"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <Field label="Тип">
              <Select
                value={f.kind}
                disabled={!!editing.id}
                onChange={(e) =>
                  patch({
                    kind: e.target.value as LlmKind,
                    cloud: e.target.value !== 'openai',
                  })
                }
              >
                {(Object.keys(KIND_LABEL) as LlmKind[]).map((k) => (
                  <option key={k} value={k}>
                    {KIND_LABEL[k]}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Название (как будет в списке)">
              <Input value={f.name} onChange={(e) => patch({ name: e.target.value })} required />
            </Field>
            <Field
              label={KEY_LABEL[f.kind]}
              hint={
                editing.hasKey
                  ? `Сейчас задан ключ ${editing.keyHint}. Оставьте поле пустым, чтобы не менять.`
                  : undefined
              }
            >
              <Input
                type="password"
                autoComplete="off"
                value={f.apiKey ?? ''}
                onChange={(e) => patch({ apiKey: e.target.value, clearKey: false })}
              />
            </Field>
            {editing.hasKey && (
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="size-5"
                  checked={!!f.clearKey}
                  onChange={(e) => patch({ clearKey: e.target.checked })}
                />
                Стереть сохранённый ключ
              </label>
            )}
            {f.kind === 'yandex' && (
              <Field label="ID каталога Yandex Cloud">
                <Input
                  value={f.folderId}
                  onChange={(e) => patch({ folderId: e.target.value })}
                  required
                />
              </Field>
            )}
            <Field
              label={
                f.kind === 'openai'
                  ? 'Адрес сервера (с /v1 на конце)'
                  : 'Адрес API (необязательно — по умолчанию стандартный)'
              }
              hint={f.kind === 'openai' ? 'Например http://10.0.0.5:8000/v1' : undefined}
            >
              <Input
                value={f.baseUrl}
                onChange={(e) => patch({ baseUrl: e.target.value })}
                required={f.kind === 'openai'}
              />
            </Field>
            {f.kind === 'gigachat' && (
              <>
                <Field
                  label="Scope"
                  hint="По умолчанию GIGACHAT_API_PERS (физлица); для организаций — GIGACHAT_API_B2B или GIGACHAT_API_CORP"
                >
                  <Input
                    value={f.scope}
                    onChange={(e) => patch({ scope: e.target.value })}
                    placeholder="GIGACHAT_API_PERS"
                  />
                </Field>
                <Field
                  label="Файл сертификата Минцифры (необязательно)"
                  hint="Путь на сервере. Нужен, если проверка сертификата GigaChat не проходит."
                >
                  <Input value={f.caBundle} onChange={(e) => patch({ caBundle: e.target.value })} />
                </Field>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    className="size-5"
                    checked={f.verifySsl}
                    onChange={(e) => patch({ verifySsl: e.target.checked })}
                  />
                  Проверять сертификат сервера (отключайте только для отладки)
                </label>
              </>
            )}
            {f.kind === 'openai' && (
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="size-5"
                  checked={f.cloud}
                  onChange={(e) => patch({ cloud: e.target.checked })}
                />
                Сервер вне нашей сети (данные уходят наружу)
              </label>
            )}
            <Field label="Модели — по одной в строке" hint={MODEL_HINT[f.kind]}>
              <Textarea
                rows={4}
                value={editing.modelsText}
                onChange={(e) => setEditing((x) => (x ? { ...x, modelsText: e.target.value } : x))}
                spellCheck={false}
              />
            </Field>
            <div className="flex gap-2">
              <Button type="submit" disabled={save.isPending}>
                {save.isPending && <Loader2 className="animate-spin" />}
                {ru.common.save}
              </Button>
              <Button variant="outline" onClick={() => setEditing(null)}>
                {ru.common.cancel}
              </Button>
            </div>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}

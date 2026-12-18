import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, ArrowLeft, ArrowRight, CheckCircle2, ListChecks, Pencil, RotateCcw, Send } from 'lucide-react';
import { api } from '@/api';
import { cn } from '@/lib/utils';
import {
  answerText,
  cleanOrphaned,
  compileAnswers,
  validate,
  visibleQuestions,
  type AnswerValue,
  type Answers,
  type PassportValue,
  type PressureValue,
  type PulseValue,
  type Question,
} from './questions';
import { MultiInput, PassportInput, PressureInput, PulseInput, RadioInput, TextInput } from './inputs';

type Stage = 'survey' | 'summary' | 'sending' | 'sent';

interface Saved {
  answers: Answers;
  index: number;
  stage: Stage;
}

const STORAGE_KEY = 'cardio-survey-draft-v1';
const CLINIC = 'Кардиологический центр';

function loadSaved(): Saved {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const s = JSON.parse(raw) as Saved;
      if (s.stage === 'sending') s.stage = 'summary';
      return s;
    }
  } catch {
    /* хранилище недоступно — начинаем с нуля */
  }
  return { answers: {}, index: 0, stage: 'survey' };
}

function persist(s: Saved | null) {
  try {
    if (s) localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

// Кнопки «Назад / Далее»: изумрудные, как в прежнем вопроснике; текст крупный и жирный (AA для крупного текста)
const navBtn =
  'inline-flex min-h-14 items-center justify-center gap-2 rounded-lg border-2 border-[#047857] bg-[#047857] px-6 text-lg font-bold text-white shadow-sm transition hover:bg-[#065F46] disabled:opacity-60 cursor-pointer [&_svg]:size-6';
const navBtnSecondary =
  'inline-flex min-h-14 items-center justify-center gap-2 rounded-lg border-2 border-[#047857] bg-white px-6 text-lg font-bold text-[#065F46] transition hover:bg-[#ECFDF5] disabled:opacity-60 cursor-pointer [&_svg]:size-6';

export function SurveyPage() {
  const [state, setState] = useState<Saved>(loadSaved);
  const [warning, setWarning] = useState<string | null>(null);
  const [fromSummary, setFromSummary] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);

  const { answers, index, stage } = state;
  const visible = visibleQuestions(answers);
  const current: Question | undefined = visible[index];

  // если после правки уточнения исчезли и индекс вышел за край — показываем сводку
  useEffect(() => {
    if (stage === 'survey' && !current) setState((s) => ({ ...s, stage: 'summary' }));
  }, [stage, current]);

  useEffect(() => {
    if (stage !== 'sent') persist(state);
  }, [state, stage]);

  useEffect(() => {
    document.title = 'Анкета пациента — ' + CLINIC;
  }, []);

  useEffect(() => {
    setWarning(null);
    titleRef.current?.focus();
  }, [index, stage]);

  const setAnswer = (v: AnswerValue) => {
    setWarning(null);
    setState((s) => ({ ...s, answers: cleanOrphaned({ ...s.answers, [current!.id]: v }) }));
  };

  const next = () => {
    if (!current) return;
    const err = validate(current, answers[current.id]);
    if (err) return setWarning(err);
    const clean = cleanOrphaned(answers);
    const vis = visibleQuestions(clean);
    const nextIndex = index + 1;
    setState({ answers: clean, index: nextIndex, stage: nextIndex >= vis.length ? 'summary' : 'survey' });
    if (nextIndex >= vis.length) setFromSummary(false);
  };

  const back = () => setState((s) => ({ ...s, index: Math.max(0, s.index - 1) }));

  const toSummary = () => {
    if (!current) return;
    const err = validate(current, answers[current.id]);
    if (err) return setWarning(err);
    // если после правки появились новые уточнения без ответа — ведём на первое из них
    const clean = cleanOrphaned(answers);
    const vis = visibleQuestions(clean);
    const firstMissing = vis.findIndex((q) => validate(q, clean[q.id]) !== null);
    if (firstMissing !== -1) {
      setState({ answers: clean, index: firstMissing, stage: 'survey' });
      setWarning('Появился уточняющий вопрос — ответьте на него, пожалуйста.');
      return;
    }
    setFromSummary(false);
    setState({ answers: clean, index: vis.length, stage: 'summary' });
  };

  const edit = (i: number) => {
    setFromSummary(true);
    setState((s) => ({ ...s, index: i, stage: 'survey' }));
  };

  const submit = async () => {
    setSendError(null);
    setState((s) => ({ ...s, stage: 'sending' }));
    try {
      const fio = (answers.q_intro as PassportValue | undefined)?.fio.trim() || 'пациент';
      const text = compileAnswers(answers);
      const session = await api.createSession({ title: `Анкета: ${fio}` });
      const file = new File([text], `Анкета_${fio.replace(/[^\p{L}\p{N}]+/gu, '_')}.txt`, {
        type: 'text/plain',
      });
      await api.uploadFiles(session.id, [file]);
      persist(null);
      setState((s) => ({ ...s, stage: 'sent' }));
    } catch (e) {
      setSendError(e instanceof Error ? e.message : 'Не удалось отправить анкету.');
      setState((s) => ({ ...s, stage: 'summary' }));
    }
  };

  const restart = () => {
    persist(null);
    setFromSummary(false);
    setState({ answers: {}, index: 0, stage: 'survey' });
  };

  return (
    <div className="min-h-dvh bg-[#F5F0E8] text-[#1F2937]">
      <div className="mx-auto max-w-6xl px-4 py-5 md:px-6">
        <header className="mb-6 rounded-xl bg-[#047857] p-6 shadow-[0_4px_14px_rgba(4,120,87,0.15)]">
          <h1 className="text-2xl font-extrabold text-white md:text-[1.6rem]">
            <span aria-hidden>🫀 </span>
            {CLINIC}
          </h1>
          <p className="mt-1 text-[#D1FAE5]">Электронный модуль предварительного сбора кардиологического анамнеза</p>
        </header>

        <div className="grid gap-6 md:grid-cols-[260px_1fr]">
          <Progress visible={visible} answers={answers} index={index} stage={stage} />

          <main>
            {stage === 'survey' && current && (
              <section className="rounded-2xl border border-[#E5DED2] bg-white px-5 py-7 shadow-[0_6px_20px_rgba(0,0,0,0.06)] md:px-8 md:py-9">
                <div className="mb-3 flex items-center gap-3">
                  <p className="shrink-0 font-semibold text-[#475569]">
                    Вопрос {index + 1} из {visible.length}
                  </p>
                  <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#E7DFD2] max-md:hidden" aria-hidden>
                    <div className="h-full rounded-full bg-[#047857] transition-all" style={{ width: `${(index / visible.length) * 100}%` }} />
                  </div>
                </div>
                <h2 ref={titleRef} tabIndex={-1} className="mb-3 text-[1.6rem] font-extrabold text-[#064E3B] outline-none focus-visible:outline-none">
                  {current.title}
                </h2>
                <p className="mb-6 text-lg leading-relaxed text-[#1F2937]">{current.text}</p>

                <QuestionInput key={current.id} q={current} value={answers[current.id]} onChange={setAnswer} />

                {warning && (
                  <p role="alert" className="mt-5 flex items-start gap-2 rounded-lg bg-[#FEF9C3] p-3 text-lg text-[#713F12]">
                    <AlertTriangle className="mt-1 size-5 shrink-0" aria-hidden />
                    {warning}
                  </p>
                )}

                <div className="mt-8 flex flex-wrap gap-3">
                  {index > 0 && (
                    <button type="button" onClick={back} className={navBtnSecondary}>
                      <ArrowLeft />
                      Назад
                    </button>
                  )}
                  <button type="button" onClick={next} className={navBtn}>
                    Далее
                    <ArrowRight />
                  </button>
                  {fromSummary && (
                    <button type="button" onClick={toSummary} className={navBtnSecondary}>
                      <ListChecks />
                      Сохранить и вернуться к сводке
                    </button>
                  )}
                </div>
              </section>
            )}

            {(stage === 'summary' || stage === 'sending') && (
              <section>
                <h2 ref={titleRef} tabIndex={-1} className="mb-3 text-2xl font-bold outline-none focus-visible:outline-none">
                  Проверьте ваши ответы
                </h2>
                <p className="mb-5 rounded-lg bg-[#DBEAFE] p-4 text-lg text-[#1E3A8A]">
                  Это краткая сводка собранной информации. Если вы хотите что-то исправить, нажмите кнопку «Изменить»
                  рядом с нужным пунктом.
                </p>
                <ol className="space-y-3">
                  {visible.map((q, i) => (
                    <li key={q.id} className="flex flex-wrap items-start gap-3 rounded-lg border-l-[5px] border-[#047857] bg-white px-5 py-4 shadow-[0_2px_8px_rgba(0,0,0,0.05)]">
                      <div className="min-w-0 flex-1">
                        <p className="font-bold text-[#047857]">{q.text}</p>
                        <p className="mt-1 text-lg">{answerText(q, answers[q.id])}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => edit(i)}
                        disabled={stage === 'sending'}
                        className="inline-flex min-h-12 items-center gap-2 rounded-lg border-2 border-[#047857] px-4 text-lg font-semibold text-[#047857] hover:bg-[#ECFDF5] cursor-pointer [&_svg]:size-5"
                        aria-label={`Изменить: ${q.title}`}
                      >
                        <Pencil />
                        Изменить
                      </button>
                    </li>
                  ))}
                </ol>
                {sendError && (
                  <p role="alert" className="mt-5 rounded-lg bg-[#FEE2E2] p-4 text-lg text-[#7F1D1D]">
                    Не удалось отправить анкету: {sendError}. Проверьте подключение и попробуйте ещё раз.
                  </p>
                )}
                <button
                  type="button"
                  onClick={submit}
                  disabled={stage === 'sending'}
                  className={cn(navBtn, 'mt-6 w-full text-xl')}
                >
                  <Send />
                  {stage === 'sending' ? 'Отправляем…' : 'Всё верно, отправить анкету врачу'}
                </button>
              </section>
            )}

            {stage === 'sent' && (
              <section className="rounded-2xl bg-white p-8 text-center shadow-[0_8px_24px_rgba(0,0,0,0.08)]">
                <CheckCircle2 className="mx-auto size-16 text-[#047857]" aria-hidden />
                <h2 ref={titleRef} tabIndex={-1} className="mt-4 text-2xl font-bold outline-none focus-visible:outline-none">
                  Спасибо! Ваши ответы переданы врачу
                </h2>
                <p className="mx-auto mt-3 max-w-xl text-lg">
                  Врач ознакомится с ними перед приёмом. Возьмите с собой на приём дневник давления и пульса (если вели),
                  список лекарств с дозировками, плёнки ЭКГ, выписки и результаты анализов.
                </p>
                <button type="button" onClick={restart} className={cn(navBtn, 'mt-6')}>
                  <RotateCcw />
                  Начать новый опрос пациента
                </button>
              </section>
            )}
          </main>
        </div>
      </div>
    </div>
  );
}

function QuestionInput({
  q,
  value,
  onChange,
}: {
  q: Question;
  value: AnswerValue | undefined;
  onChange: (v: AnswerValue) => void;
}) {
  switch (q.type) {
    case 'textarea':
      return <TextInput label={q.title} value={value as string | undefined} onChange={onChange} />;
    case 'radio':
      return <RadioInput label={q.title} options={q.options!} value={value as string | undefined} onChange={onChange} />;
    case 'multiselect':
      return (
        <MultiInput
          label={q.title}
          options={q.options!}
          exclusive={q.exclusive}
          value={value as string[] | undefined}
          onChange={onChange}
        />
      );
    case 'passport':
      return <PassportInput value={value as PassportValue | undefined} onChange={onChange} />;
    case 'pressure':
      return <PressureInput label={q.title} value={value as PressureValue | undefined} onChange={onChange} />;
    case 'pulse':
      return <PulseInput label={q.title} value={value as PulseValue | undefined} onChange={onChange} />;
  }
}

/** Прогресс заполнения: зелёный — отвечено, оранжевый — текущий, серый — впереди */
function Progress({
  visible,
  answers,
  index,
  stage,
}: {
  visible: Question[];
  answers: Answers;
  index: number;
  stage: Stage;
}) {
  const done = stage === 'survey' ? index : visible.length;
  return (
    <aside aria-label="Прогресс заполнения" className="md:sticky md:top-4 md:self-start">
      {/* на телефоне — компактная полоса */}
      <div className="md:hidden">
        <p className="mb-1 font-semibold">
          Заполнено {Math.min(done, visible.length)} из {visible.length}
        </p>
        <div className="h-3 overflow-hidden rounded bg-[#E7DFD2]">
          <div className="h-full bg-[#047857]" style={{ width: `${(done / visible.length) * 100}%` }} />
        </div>
      </div>
      <div className="hidden rounded-xl bg-white/70 p-4 md:block">
        <h2 className="mb-3 text-lg font-bold">Прогресс заполнения</h2>
        <ol className="space-y-1.5">
          {visible.map((q, i) => {
            const answered = q.id in answers && (i < index || stage !== 'survey');
            const isCurrent = i === index && stage === 'survey';
            return (
              <li key={q.id} className={cn('flex items-center gap-2', isCurrent && 'font-bold')}>
                <span
                  aria-hidden
                  className={cn(
                    'size-3.5 shrink-0 rounded-full border',
                    answered
                      ? 'border-[#15803D] bg-[#22C55E]'
                      : isCurrent
                        ? 'border-[#C2410C] bg-[#F97316]'
                        : 'border-slate-400 bg-white',
                  )}
                />
                <span>
                  {q.title}
                  <span className="sr-only">
                    {answered ? ' — отвечено' : isCurrent ? ' — текущий вопрос' : ''}
                  </span>
                </span>
              </li>
            );
          })}
        </ol>
      </div>
    </aside>
  );
}

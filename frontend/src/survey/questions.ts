/**
 * Вопросы анкеты — дословно из прежнего Streamlit-вопросника (frontend/app.py, QUESTIONS).
 * Изменён только способ ввода ответа:
 *  - pressure / pulse: сначала диапазоны, последним — «указать точно»;
 *  - passport: отдельные поля ФИО, возраст, рост, вес (рост/вес — «если помните»).
 */

import { plural } from '@/lib/format';

export type QuestionType = 'textarea' | 'radio' | 'multiselect' | 'pressure' | 'pulse' | 'passport';

export interface Question {
  id: string;
  title: string;
  text: string;
  type: QuestionType;
  options?: string[];
  /** вопрос показывается, только если ответ на `id` равен значению (или одному из значений) */
  dependsOn?: [string, string | string[]];
  /** варианты, которые нельзя совмещать с другими в multiselect */
  exclusive?: string;
}

export const QUESTIONS: Question[] = [
  {
    id: 'q_intro',
    title: 'Паспортные данные',
    text: 'Пожалуйста, укажите ваше ФИО, возраст (а также рост и вес, если помните):',
    type: 'passport',
  },
  {
    id: 'q_pain',
    title: 'Боли в груди',
    text: 'Беспокоят ли вас давящие, жгучие или сжимающие боли за грудиной?',
    type: 'radio',
    options: ['Да', 'Нет', 'Не знаю / Не обращал внимания'],
  },
  {
    id: 'q_pain_details',
    title: 'Характер боли (уточнение)',
    text: 'Опишите боль подробнее: как она ощущается, что ее провоцирует (например, ходьба, стресс), сколько она обычно длится и чем вы ее снимаете?',
    type: 'textarea',
    dependsOn: ['q_pain', 'Да'],
  },
  {
    id: 'q_breath',
    title: 'Одышка и отеки',
    text: 'Бывает ли у вас одышка при обычной ходьбе или когда вы ложитесь горизонтально? Отекают ли у вас ноги к вечеру?',
    type: 'radio',
    options: ['Да', 'Нет', 'Иногда'],
  },
  {
    id: 'q_breath_details',
    title: 'Одышка (уточнение)',
    text: 'Расскажите подробнее: в какие моменты тяжело дышать и насколько сильно отекают ноги?',
    type: 'textarea',
    dependsOn: ['q_breath', 'Да'],
  },
  {
    id: 'q_rhythm',
    title: 'Перебои в сердце',
    text: 'Бывают ли приступы внезапного сильного или неритмичного сердцебиения, ощущение «замирания» или «кувыркания» сердца в груди?',
    type: 'radio',
    options: ['Да', 'Нет'],
  },
  {
    id: 'q_faint',
    title: 'Головокружения',
    text: 'Случались ли у вас внезапные приступы резкой слабости, потемнения в глазах, сильного головокружения или потери сознания?',
    type: 'radio',
    options: ['Да', 'Нет'],
  },
  {
    id: 'q_pressure_work',
    title: 'Рабочее давление',
    text: 'Какое у вас обычно артериальное давление (ваше привычное «рабочее» давление)?',
    type: 'pressure',
  },
  {
    id: 'q_pressure_max',
    title: 'Максимальное давление',
    text: 'Какое самое высокое давление у вас когда-либо фиксировали (максимальные цифры)?',
    type: 'pressure',
  },
  {
    id: 'q_pulse',
    title: 'Пульс',
    text: 'Какой у вас обычно пульс в состоянии покоя (когда вы просто сидите или лежите)?',
    type: 'pulse',
  },
  {
    id: 'q_walk',
    title: 'Темп ходьбы',
    text: 'Какой у вас обычно темп ходьбы на улице?',
    type: 'radio',
    options: ['Медленный', 'Умеренный', 'Быстрый', 'Затрудняюсь ответить'],
  },
  {
    id: 'q_salt',
    title: 'Привычка к соли',
    text: 'Имеете ли вы привычку подсаливать готовую еду в тарелке, даже не пробуя ее?',
    type: 'radio',
    options: ['Да', 'Нет', 'Иногда'],
  },
  {
    id: 'q_smoke',
    title: 'Курение',
    text: 'Вы курите?',
    type: 'radio',
    options: ['Да', 'Нет, бросил', 'Никогда не курил'],
  },
  {
    id: 'q_smoke_details',
    title: 'Курение (уточнение)',
    text: 'Расскажите подробнее: сколько лет курите (или курили), сколько сигарет в день? Если бросили — как давно?',
    type: 'textarea',
    dependsOn: ['q_smoke', ['Да', 'Нет, бросил']],
  },
  {
    id: 'q_alcohol',
    title: 'Алкоголь',
    text: 'Употребляете ли вы алкоголь?',
    type: 'radio',
    options: ['Да', 'Нет'],
  },
  {
    id: 'q_alcohol_details',
    title: 'Алкоголь (уточнение)',
    text: 'Какой именно алкоголь вы употребляете, как часто и в каких количествах (например: вино 2 раза в неделю по бокалу)?',
    type: 'textarea',
    dependsOn: ['q_alcohol', 'Да'],
  },
  {
    id: 'q_family',
    title: 'Семейный анамнез',
    text: 'Были ли у ваших кровных родственников (родители, братья, сестры) ранние инфаркты, инсульты или гипертония?',
    type: 'radio',
    options: ['Да', 'Нет', 'Не знаю'],
  },
  {
    id: 'q_allergy',
    title: 'Аллергия',
    text: 'Есть ли у вас аллергия на какие-нибудь лекарства или пищевые продукты?',
    type: 'radio',
    options: ['Да', 'Нет', 'Не знаю'],
  },
  {
    id: 'q_allergy_details',
    title: 'Аллергия (уточнение)',
    text: 'Напишите, на что именно у вас аллергия и как она обычно проявляется (например, сыпь, отек, зуд)?',
    type: 'textarea',
    dependsOn: ['q_allergy', 'Да'],
  },
  {
    id: 'q_meds',
    title: 'Прием лекарств',
    text: 'Принимаете ли вы какие-нибудь таблетки или добавки на постоянной основе (каждый день)?',
    type: 'radio',
    options: ['Да', 'Нет'],
  },
  {
    id: 'q_meds_details',
    title: 'Лекарства (уточнение)',
    text: 'Перечислите названия препаратов и их дозировки, если помните (например: Конкор 5 мг утром, Тромбо АСС 100 мг вечером).',
    type: 'textarea',
    dependsOn: ['q_meds', 'Да'],
  },
  {
    id: 'q_history',
    title: 'Диагнозы',
    text: 'Отметьте, если у вас когда-либо были официально диагностированы следующие заболевания (можно выбрать несколько):',
    type: 'multiselect',
    options: [
      'Гипертония',
      'Ишемическая болезнь сердца (ИБС)',
      'Инфаркт',
      'Инсульт',
      'Сахарный диабет',
      'Ничего из перечисленного',
    ],
    exclusive: 'Ничего из перечисленного',
  },
  {
    id: 'q_surgery',
    title: 'Операции',
    text: 'Делали ли вам когда-нибудь операции на сердце или сосудах (например, установка стентов, кардиостимулятора, шунтирование)?',
    type: 'radio',
    options: ['Да', 'Нет'],
  },
];

/** Диапазоны давления — по степеням АГ из клинических рекомендаций, простыми словами */
export const PRESSURE_RANGES = [
  'Ниже 120/80',
  '120–129 / 80–84',
  '130–139 / 85–89',
  '140–159 / 90–99',
  '160–179 / 100–109',
  '180/110 и выше',
  'Не знаю, не измеряю',
];

export const PULSE_RANGES = ['Меньше 60', '60–80', '81–100', 'Больше 100', 'Не знаю, не измерял(а)'];

// ---------- значения ответов ----------

export interface PassportValue {
  fio: string;
  age: string;
  height: string;
  weight: string;
  heightUnknown: boolean;
  weightUnknown: boolean;
}

/** choice — выбранный диапазон или 'exact' (точные цифры) */
export interface PressureValue {
  choice: string | null;
  sys: string;
  dia: string;
}

export interface PulseValue {
  choice: string | null;
  exact: string;
}

export type AnswerValue = string | string[] | PassportValue | PressureValue | PulseValue;
export type Answers = Record<string, AnswerValue>;

export const EXACT = 'exact';

export function visibleQuestions(answers: Answers): Question[] {
  return QUESTIONS.filter((q) => {
    if (!q.dependsOn) return true;
    const [dep, expected] = q.dependsOn;
    const val = answers[dep];
    return Array.isArray(expected) ? expected.includes(val as string) : val === expected;
  });
}

/** Убираем ответы на уточнения, которые больше не показываются (как clean_orphaned_answers) */
export function cleanOrphaned(answers: Answers): Answers {
  const ids = new Set(visibleQuestions(answers).map((q) => q.id));
  return Object.fromEntries(Object.entries(answers).filter(([k]) => ids.has(k)));
}

const num = (s: string) => Number(s.replace(',', '.'));
const isInt = (s: string, min: number, max: number) =>
  /^\d+([.,]\d+)?$/.test(s.trim()) && num(s) >= min && num(s) <= max;

/** null — ответ полный; иначе текст подсказки, что не так */
export function validate(q: Question, v: AnswerValue | undefined): string | null {
  const empty = 'Пожалуйста, заполните поле перед переходом к следующему вопросу.';
  switch (q.type) {
    case 'textarea':
      return typeof v === 'string' && v.trim() ? null : empty;
    case 'radio':
      return typeof v === 'string' && v ? null : 'Пожалуйста, выберите один вариант.';
    case 'multiselect':
      return Array.isArray(v) && v.length ? null : 'Пожалуйста, выберите хотя бы один вариант.';
    case 'passport': {
      const p = v as PassportValue | undefined;
      if (!p || !p.fio.trim()) return 'Пожалуйста, укажите ФИО.';
      if (!isInt(p.age, 18, 120)) return 'Пожалуйста, укажите возраст числом (полных лет).';
      if (!p.heightUnknown && !isInt(p.height, 100, 250))
        return 'Укажите рост в сантиметрах (например, 172) или нажмите «Не помню».';
      if (!p.weightUnknown && !isInt(p.weight, 30, 300))
        return 'Укажите вес в килограммах (например, 80) или нажмите «Не помню».';
      return null;
    }
    case 'pressure': {
      const p = v as PressureValue | undefined;
      if (!p || !p.choice) return 'Пожалуйста, укажите верхнее и нижнее давление или отметьте «Не знаю, не измеряю».';
      if (p.choice !== EXACT) return null;
      if (!isInt(p.sys, 60, 300) || !isInt(p.dia, 30, 200))
        return 'Укажите верхнее и нижнее давление числами (например, 135 и 85).';
      if (num(p.sys) <= num(p.dia)) return 'Верхнее давление должно быть больше нижнего.';
      return null;
    }
    case 'pulse': {
      const p = v as PulseValue | undefined;
      if (!p || !p.choice) return 'Пожалуйста, выберите вариант или укажите точное значение.';
      if (p.choice === EXACT && !isInt(p.exact, 20, 250))
        return 'Укажите пульс числом ударов в минуту (например, 72).';
      return null;
    }
  }
}

/** Ответ в виде текста — для сводки и для отправки в модель */
export function answerText(q: Question, v: AnswerValue | undefined): string {
  if (v === undefined) return 'Нет ответа';
  switch (q.type) {
    case 'passport': {
      const p = v as PassportValue;
      return [
        `ФИО: ${p.fio.trim()}`,
        `возраст: ${p.age.trim()} ${plural(Math.floor(Number(p.age.replace(',', '.'))), ['год', 'года', 'лет'])}`,
        `рост: ${p.heightUnknown ? 'не помню' : `${p.height.trim()} см`}`,
        `вес: ${p.weightUnknown ? 'не помню' : `${p.weight.trim()} кг`}`,
      ].join('; ');
    }
    case 'pressure': {
      const p = v as PressureValue;
      if (p.choice === EXACT) return `${p.sys.trim()}/${p.dia.trim()} мм рт. ст. (точные цифры)`;
      return p.choice?.startsWith('Не знаю') ? p.choice : `${p.choice} мм рт. ст. (диапазон)`;
    }
    case 'pulse': {
      const p = v as PulseValue;
      if (p.choice === EXACT) return `${p.exact.trim()} уд/мин (точное значение)`;
      return p.choice?.startsWith('Не знаю') ? (p.choice ?? '') : `${p.choice} уд/мин (диапазон)`;
    }
    case 'multiselect':
      return (v as string[]).join(', ');
    default:
      return String(v);
  }
}

/** Текст анкеты в том же формате, что собирал прежний app.py */
export function compileAnswers(answers: Answers): string {
  const lines = ['АНКЕТА ПАЦИЕНТА (заполнена самостоятельно)', ''];
  for (const q of visibleQuestions(answers)) {
    lines.push(`ВОПРОС: ${q.text}`, `ОТВЕТ: ${answerText(q, answers[q.id])}`, '');
  }
  return lines.join('\n');
}

/**
 * Korean Hangul syllable decomposer & 5-stage KSL fingerspelling curriculum.
 * Grounded in National Institute of Korean Language (국립국어원) fingerspelling pedagogy
 * and Motor Learning Guidance Fading principles.
 */

const CHOSUNG = [
  "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
  "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
] as const;

const JUNGSUNG = [
  "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
  "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
] as const;

const JONGSUNG = [
  "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
  "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
  "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
] as const;

const COMPLEX_VOWEL_SPLIT: Record<string, string[]> = {
  ㅘ: ["ㅗ", "ㅏ"],
  ㅙ: ["ㅗ", "ㅐ"],
  ㅝ: ["ㅜ", "ㅓ"],
  ㅞ: ["ㅜ", "ㅔ"],
};

const COMPLEX_JONG_SPLIT: Record<string, string[]> = {
  ㄳ: ["ㄱ", "ㅅ"],
  ㄵ: ["ㄴ", "ㅈ"],
  ㄶ: ["ㄴ", "ㅎ"],
  ㄺ: ["ㄹ", "ㄱ"],
  ㄻ: ["ㄹ", "ㅁ"],
  ㄼ: ["ㄹ", "ㅂ"],
  ㄽ: ["ㄹ", "ㅅ"],
  ㄾ: ["ㄹ", "ㅌ"],
  ㄿ: ["ㄹ", "ㅍ"],
  ㅀ: ["ㄹ", "ㅎ"],
  ㅄ: ["ㅂ", "ㅅ"],
};

export interface SyllableDrillStep {
  syllable: string;
  jamo: string[];
}

export function decomposeHangul(word: string): SyllableDrillStep[] {
  const steps: SyllableDrillStep[] = [];
  for (const ch of word.trim()) {
    const code = ch.charCodeAt(0);
    if (code >= 0xac00 && code <= 0xd7a3) {
      const offset = code - 0xac00;
      const choIdx = Math.floor(offset / (21 * 28));
      const jungIdx = Math.floor((offset % (21 * 28)) / 28);
      const jongIdx = offset % 28;

      const jamo: string[] = [CHOSUNG[choIdx]];
      const jung = JUNGSUNG[jungIdx];
      if (COMPLEX_VOWEL_SPLIT[jung]) {
        jamo.push(...COMPLEX_VOWEL_SPLIT[jung]);
      } else {
        jamo.push(jung);
      }

      const jong = JONGSUNG[jongIdx];
      if (jong) {
        if (COMPLEX_JONG_SPLIT[jong]) {
          jamo.push(...COMPLEX_JONG_SPLIT[jong]);
        } else {
          jamo.push(jong);
        }
      }
      steps.push({ syllable: ch, jamo });
    } else if (ch === " ") {
      steps.push({ syllable: "␣", jamo: ["space"] });
    } else {
      steps.push({ syllable: ch, jamo: [ch] });
    }
  }
  return steps;
}

export type StageGuideMode = "full" | "summary" | "faded";

export interface LearningStage {
  id: number;
  shortTitle: string;
  title: string;
  description: string;
  kind: "jamo" | "mixed" | "word";
  guideMode: StageGuideMode;
  items: string[];
}

export const LEARNING_STAGES: LearningStage[] = [
  {
    id: 1,
    shortTitle: "1단계",
    title: "입문 · 쉬운 자음",
    description: "글자 모양을 그대로 본떠 손가락 부담이 적은 기초 자음 5개를 먼저 익힙니다.",
    kind: "jamo",
    guideMode: "full",
    items: ["ㄱ", "ㄴ", "ㅁ", "ㅅ", "ㅇ"],
  },
  {
    id: 2,
    shortTitle: "2단계",
    title: "기초 · 기본 모음",
    description: "손가락 방향(위·아래·앞·옆)과 손바닥 앞/뒷면 감각을 잡는 기본 모음 6개입니다.",
    kind: "jamo",
    guideMode: "full",
    items: ["ㅏ", "ㅓ", "ㅗ", "ㅜ", "ㅡ", "ㅣ"],
  },
  {
    id: 3,
    shortTitle: "3단계",
    title: "중급 · 응용 자음",
    description: "손가락을 더 펴거나 굽혀 모양을 확장하는 나머지 자음 9개를 연습합니다.",
    kind: "jamo",
    guideMode: "summary",
    items: ["ㄷ", "ㄹ", "ㅂ", "ㅈ", "ㅎ", "ㅋ", "ㅌ", "ㅍ", "ㅊ"],
  },
  {
    id: 4,
    shortTitle: "4단계",
    title: "심화 · 복합 모음과 변별",
    description: "비슷해서 헷갈리기 쉬운 모음과 방향 차이를 그림 힌트 없이 스스로 구분해 봅니다.",
    kind: "mixed",
    guideMode: "faded",
    items: ["ㅑ", "ㅕ", "ㅛ", "ㅠ", "ㅐ", "ㅔ", "ㅚ", "ㅟ", "ㅢ"],
  },
  {
    id: 5,
    shortTitle: "5단계",
    title: "실전 · 단어와 이름 쓰기",
    description: "익힌 자음과 모음을 이어 완성된 한글 단어와 내 이름을 손으로 써봅니다.",
    kind: "word",
    guideMode: "faded",
    items: ["가나", "한글", "사과", "안녕", "감사", "앉아"],
  },
];

export interface ConfusionPairDrill {
  id: string;
  title: string;
  pair: [string, string];
  tip: string;
}

export const CONFUSION_PAIR_DRILLS: ConfusionPairDrill[] = [
  {
    id: "a-o",
    title: "ㅏ / ㅗ",
    pair: ["ㅏ", "ㅗ"],
    tip: "손가락 모양은 같고 손바닥이 앞(ㅏ)인지 손등이 앞(ㅗ)인지로 구분합니다.",
  },
  {
    id: "yu-s",
    title: "ㅠ / ㅅ",
    pair: ["ㅠ", "ㅅ"],
    tip: "손등이 앞을 보게 유지하며 두 손가락 간격과 각도를 또렷이 구분하세요.",
  },
  {
    id: "g-n",
    title: "ㄱ / ㄴ",
    pair: ["ㄱ", "ㄴ"],
    tip: "엄지와 검지가 이루는 직각이 아래(ㄱ)인지 위(ㄴ)인지 확인하세요.",
  },
];

export const PRESET_WORD_DRILLS: Array<{ word: string; hint: string }> = [
  { word: "가나", hint: "받침 없는 가장 쉬운 두 글자" },
  { word: "한글", hint: "초성·중성·종성 기본 조합" },
  { word: "사과", hint: "받침 없는 글자와 복합 모음(ㅘ)" },
  { word: "안녕", hint: "ㄴ·ㅇ 받침 반복 연습" },
  { word: "감사", hint: "ㅁ 받침과 ㅅ 자음 연결" },
  { word: "앉아", hint: "겹받침(ㄵ) 분해 연습" },
];

export type LearningProgress = Record<number, string[]>;

const PROGRESS_KEY = "sonmal-learning-progress-v1";

export function loadLearningProgress(): LearningProgress {
  if (typeof localStorage === "undefined") return {};
  try {
    const raw = localStorage.getItem(PROGRESS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as LearningProgress;
    return typeof parsed === "object" && parsed !== null ? parsed : {};
  } catch {
    return {};
  }
}

export function markStageItemDone(
  current: LearningProgress,
  stageId: number,
  item: string
): LearningProgress {
  const existing = current[stageId] ?? [];
  if (existing.includes(item)) return current;
  const next: LearningProgress = {
    ...current,
    [stageId]: [...existing, item],
  };
  if (typeof localStorage !== "undefined") {
    try {
      localStorage.setItem(PROGRESS_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
  }
  return next;
}

export function resetLearningProgress(): LearningProgress {
  if (typeof localStorage !== "undefined") {
    try {
      localStorage.removeItem(PROGRESS_KEY);
    } catch {
      // ignore
    }
  }
  return {};
}

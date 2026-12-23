/**
 * Korean Hangul syllable decomposer & structured Coach drill curricula.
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
    tip: "검지 방향은 같지만 손바닥이 앞(ㅏ)인지 옆/위(ㅗ)인지로 구분합니다.",
  },
  {
    id: "yu-s",
    title: "ㅠ / ㅅ",
    pair: ["ㅠ", "ㅅ"],
    tip: "두 손가락 모양이 유사하므로 손목 기울기와 손등 각도를 또렷하게 유지하세요.",
  },
  {
    id: "yeo-ye",
    title: "ㅕ / ㅖ",
    pair: ["ㅕ", "ㅖ"],
    tip: "손가락 끝 간격과 펼침 각도를 명확히 벌려 구분합니다.",
  },
  {
    id: "g-n",
    title: "ㄱ / ㄴ",
    pair: ["ㄱ", "ㄴ"],
    tip: "검지와 엄지가 이루는 직각 방향이 아래(ㄱ)인지 위(ㄴ)인지 확인하세요.",
  },
];

export const PRESET_WORD_DRILLS: Array<{ word: string; hint: string }> = [
  { word: "한글", hint: "초성·중성·종성 기본 조합" },
  { word: "사과", hint: "받침 없는 글자와 복합 모음(ㅘ)" },
  { word: "안녕", hint: "ㄴ·ㅇ 받침 반복 연습" },
  { word: "감사", hint: "ㅁ 받침과 ㅅ 자음 연결" },
  { word: "앉아", hint: "겹받침(ㄵ) 분해 연습" },
  { word: "우유", hint: "ㅜ·ㅠ 모음 방향 구분" },
];

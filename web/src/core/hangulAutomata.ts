/**
 * Standard Korean Dubeolsik Hangul Composition Automata.
 *
 * Supports:
 * - Syllable composition without final consonant (e.g., 가나다)
 * - Syllable splitting on vowel input ("도깨비불 현상": 간 + ㅏ -> 가나)
 * - All 11 compound final consonants (겹받침: ㄳ, ㄵ, ㄶ, ㄺ, ㄻ, ㄼ, ㄽ, ㄾ, ㄿ, ㅀ, ㅄ)
 * - All 7 compound vowels (복합 모음: ㅘ, ㅙ, ㅚ, ㅝ, ㅞ, ㅟ, ㅢ)
 * - Double consonants via dedicated gestures OR optional double-tap shortcut
 * - Jamo-level backspace decomposition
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

const CONSONANT_SET = new Set<string>(CHOSUNG);
const VOWEL_SET = new Set<string>(JUNGSUNG);
const JONGSUNG_SET = new Set<string>(JONGSUNG.filter((c) => c !== ""));

const COMPLEX_VOWEL_COMBINE: Record<string, string> = {
  "ㅗㅏ": "ㅘ",
  "ㅗㅐ": "ㅙ",
  "ㅗㅣ": "ㅚ",
  "ㅜㅓ": "ㅝ",
  "ㅜㅔ": "ㅞ",
  "ㅜㅣ": "ㅟ",
  "ㅡㅣ": "ㅢ",
};

const COMPLEX_VOWEL_SPLIT: Record<string, [string, string]> = {
  ㅘ: ["ㅗ", "ㅏ"],
  ㅙ: ["ㅗ", "ㅐ"],
  ㅚ: ["ㅗ", "ㅣ"],
  ㅝ: ["ㅜ", "ㅓ"],
  ㅞ: ["ㅜ", "ㅔ"],
  ㅟ: ["ㅜ", "ㅣ"],
  ㅢ: ["ㅡ", "ㅣ"],
};

const COMPLEX_JONG_COMBINE: Record<string, string> = {
  "ㄱㅅ": "ㄳ",
  "ㄴㅈ": "ㄵ",
  "ㄴㅎ": "ㄶ",
  "ㄹㄱ": "ㄺ",
  "ㄹㅁ": "ㄻ",
  "ㄹㅂ": "ㄼ",
  "ㄹㅅ": "ㄽ",
  "ㄹㅌ": "ㄾ",
  "ㄹㅍ": "ㄿ",
  "ㄹㅎ": "ㅀ",
  "ㅂㅅ": "ㅄ",
};

const COMPLEX_JONG_SPLIT: Record<string, [string, string]> = {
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

const DOUBLE_CONSONANT_MAP: Record<string, string> = {
  ㄱ: "ㄲ",
  ㄷ: "ㄸ",
  ㅂ: "ㅃ",
  ㅅ: "ㅆ",
  ㅈ: "ㅉ",
};

function composeSyllable(cho: string, jung: string, jong: string): string {
  if (!cho && !jung) return "";
  if (cho && !jung) return cho;
  if (!cho && jung) return jung;
  const choIdx = CHOSUNG.indexOf(cho as (typeof CHOSUNG)[number]);
  const jungIdx = JUNGSUNG.indexOf(jung as (typeof JUNGSUNG)[number]);
  const jongIdx = JONGSUNG.indexOf(jong as (typeof JONGSUNG)[number]);
  if (choIdx < 0 || jungIdx < 0 || jongIdx < 0) {
    return `${cho}${jung}${jong}`;
  }
  return String.fromCharCode(0xac00 + (choIdx * 21 + jungIdx) * 28 + jongIdx);
}

export interface AutomataOptions {
  doubleConsonantShortcut?: boolean;
}

export class HangulAutomata {
  private committed = "";
  private cho = "";
  private jung = "";
  private jong = "";
  private doubleConsonantShortcut: boolean;

  constructor(options: AutomataOptions = {}) {
    this.doubleConsonantShortcut = options.doubleConsonantShortcut ?? false;
  }

  public setDoubleConsonantShortcut(enabled: boolean): void {
    this.doubleConsonantShortcut = enabled;
  }

  public getComposingChar(): string {
    return composeSyllable(this.cho, this.jung, this.jong);
  }

  public getText(): string {
    return this.committed + this.getComposingChar();
  }

  public getCommittedText(): string {
    return this.committed;
  }

  public setText(text: string): void {
    this.committed = text;
    this.cho = "";
    this.jung = "";
    this.jong = "";
  }

  public clear(): void {
    this.committed = "";
    this.cho = "";
    this.jung = "";
    this.jong = "";
  }

  public commitBuffer(): void {
    const ch = this.getComposingChar();
    if (ch) {
      this.committed += ch;
      this.cho = "";
      this.jung = "";
      this.jong = "";
    }
  }

  public space(): void {
    this.commitBuffer();
    this.committed += " ";
  }

  public backspace(): void {
    if (this.jong) {
      const split = COMPLEX_JONG_SPLIT[this.jong];
      if (split) {
        this.jong = split[0];
      } else {
        this.jong = "";
      }
      return;
    }
    if (this.jung) {
      const split = COMPLEX_VOWEL_SPLIT[this.jung];
      if (split) {
        this.jung = split[0];
      } else {
        this.jung = "";
      }
      return;
    }
    if (this.cho) {
      this.cho = "";
      return;
    }
    if (this.committed.length > 0) {
      this.committed = this.committed.slice(0, -1);
    }
  }

  public input(symbol: string): string {
    const s = symbol.trim();
    if (!s) return this.getText();

    if (s === "space" || s === " ") {
      this.space();
      return this.getText();
    }
    if (s === "clear") {
      this.clear();
      return this.getText();
    }
    if (s === "backspace") {
      this.backspace();
      return this.getText();
    }

    if (CONSONANT_SET.has(s)) {
      this.inputConsonant(s);
    } else if (VOWEL_SET.has(s)) {
      this.inputVowel(s);
    } else {
      this.commitBuffer();
      this.committed += s;
    }
    return this.getText();
  }

  private inputConsonant(c: string): void {
    // State 0: Empty buffer
    if (!this.cho && !this.jung) {
      this.cho = c;
      return;
    }

    // State 1: Only cho present
    if (this.cho && !this.jung) {
      if (
        this.doubleConsonantShortcut &&
        this.cho === c &&
        DOUBLE_CONSONANT_MAP[c]
      ) {
        this.cho = DOUBLE_CONSONANT_MAP[c];
        return;
      }
      this.commitBuffer();
      this.cho = c;
      return;
    }

    // State 2: cho + jung present, no jong
    if (this.cho && this.jung && !this.jong) {
      if (JONGSUNG_SET.has(c)) {
        this.jong = c;
      } else {
        // Consonants like ㄸ, ㅃ, ㅉ cannot be final consonant
        this.commitBuffer();
        this.cho = c;
      }
      return;
    }

    // State 3: cho + jung + jong present
    if (this.cho && this.jung && this.jong) {
      const combined = COMPLEX_JONG_COMBINE[this.jong + c];
      if (combined) {
        this.jong = combined;
        return;
      }
      if (
        this.doubleConsonantShortcut &&
        this.jong === c &&
        (c === "ㄱ" || c === "ㅅ")
      ) {
        this.jong = DOUBLE_CONSONANT_MAP[c];
        return;
      }
      this.commitBuffer();
      this.cho = c;
    }
  }

  private inputVowel(v: string): void {
    // State 0: Empty buffer -> standalone vowel
    if (!this.cho && !this.jung) {
      this.committed += v;
      return;
    }

    // State 1: cho present, no jung
    if (this.cho && !this.jung) {
      this.jung = v;
      return;
    }

    // State 2: cho + jung present, no jong
    if (this.cho && this.jung && !this.jong) {
      const combined = COMPLEX_VOWEL_COMBINE[this.jung + v];
      if (combined) {
        this.jung = combined;
        return;
      }
      this.commitBuffer();
      this.committed += v;
      return;
    }

    // State 3: cho + jung + jong present -> "도깨비불 현상" (split jong to next cho)
    if (this.cho && this.jung && this.jong) {
      const split = COMPLEX_JONG_SPLIT[this.jong];
      if (split) {
        const [firstJong, secondAsCho] = split;
        this.committed += composeSyllable(this.cho, this.jung, firstJong);
        this.cho = secondAsCho;
        this.jung = v;
        this.jong = "";
      } else {
        const nextCho = this.jong;
        this.committed += composeSyllable(this.cho, this.jung, "");
        this.cho = nextCho;
        this.jung = v;
        this.jong = "";
      }
    }
  }
}

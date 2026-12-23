export interface LabelInfo {
  id: number;
  symbol: string;
  name: string;
  category: "consonant" | "vowel" | "control";
  legacy_count: number;
  v2_count: number;
}

export const CONTROL_SYMBOLS = new Set(["clear", "space", "backspace"]);

export const DEFAULT_LABEL_SPECS: Array<Omit<LabelInfo, "legacy_count" | "v2_count">> = [
  { id: 0, symbol: "ㄱ", name: "기역", category: "consonant" },
  { id: 1, symbol: "ㄲ", name: "쌍기역", category: "consonant" },
  { id: 2, symbol: "ㄴ", name: "니은", category: "consonant" },
  { id: 3, symbol: "ㄷ", name: "디귿", category: "consonant" },
  { id: 4, symbol: "ㄸ", name: "쌍디귿", category: "consonant" },
  { id: 5, symbol: "ㄹ", name: "리을", category: "consonant" },
  { id: 6, symbol: "ㅁ", name: "미음", category: "consonant" },
  { id: 7, symbol: "ㅂ", name: "비읍", category: "consonant" },
  { id: 8, symbol: "ㅃ", name: "쌍비읍", category: "consonant" },
  { id: 9, symbol: "ㅅ", name: "시옷", category: "consonant" },
  { id: 10, symbol: "ㅇ", name: "이응", category: "consonant" },
  { id: 11, symbol: "ㅈ", name: "지읒", category: "consonant" },
  { id: 12, symbol: "ㅉ", name: "쌍지읒", category: "consonant" },
  { id: 13, symbol: "ㅊ", name: "치읓", category: "consonant" },
  { id: 14, symbol: "ㅋ", name: "키읔", category: "consonant" },
  { id: 15, symbol: "ㅌ", name: "티읕", category: "consonant" },
  { id: 16, symbol: "ㅍ", name: "피읖", category: "consonant" },
  { id: 17, symbol: "ㅎ", name: "히읗", category: "consonant" },
  { id: 38, symbol: "ㅆ", name: "쌍시옷", category: "consonant" },
  { id: 18, symbol: "ㅏ", name: "아", category: "vowel" },
  { id: 19, symbol: "ㅑ", name: "야", category: "vowel" },
  { id: 20, symbol: "ㅓ", name: "어", category: "vowel" },
  { id: 21, symbol: "ㅕ", name: "여", category: "vowel" },
  { id: 22, symbol: "ㅗ", name: "오", category: "vowel" },
  { id: 23, symbol: "ㅛ", name: "요", category: "vowel" },
  { id: 24, symbol: "ㅜ", name: "우", category: "vowel" },
  { id: 25, symbol: "ㅠ", name: "유", category: "vowel" },
  { id: 26, symbol: "ㅡ", name: "으", category: "vowel" },
  { id: 27, symbol: "ㅣ", name: "이", category: "vowel" },
  { id: 28, symbol: "ㅐ", name: "애", category: "vowel" },
  { id: 29, symbol: "ㅒ", name: "얘", category: "vowel" },
  { id: 30, symbol: "ㅔ", name: "에", category: "vowel" },
  { id: 31, symbol: "ㅖ", name: "예", category: "vowel" },
  { id: 32, symbol: "ㅚ", name: "외", category: "vowel" },
  { id: 33, symbol: "ㅟ", name: "위", category: "vowel" },
  { id: 34, symbol: "ㅢ", name: "의", category: "vowel" },
  { id: 35, symbol: "clear", name: "전체 삭제", category: "control" },
  { id: 36, symbol: "space", name: "띄어쓰기", category: "control" },
  { id: 37, symbol: "backspace", name: "한 글자 삭제", category: "control" },
];

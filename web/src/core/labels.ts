export interface LabelInfo {
  id: number;
  symbol: string;
  name: string;
  category: "consonant" | "vowel" | "control";
  legacy_count: number;
  v2_count: number;
}

export const CONTROL_SYMBOLS = new Set(["clear", "space", "backspace"]);

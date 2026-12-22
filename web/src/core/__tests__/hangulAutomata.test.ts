import { describe, expect, it } from "vitest";
import { HangulAutomata } from "../hangulAutomata";

function typeSequence(seq: string[], doubleConsonantShortcut = false): string {
  const auto = new HangulAutomata({ doubleConsonantShortcut });
  for (const s of seq) {
    auto.input(s);
  }
  return auto.getText();
}

describe("HangulAutomata", () => {
  it("composes syllables without final consonant (가나다) — fixes legacy bug", () => {
    expect(typeSequence(["ㄱ", "ㅏ", "ㄴ", "ㅏ", "ㄷ", "ㅏ"])).toBe("가나다");
  });

  it("handles 도깨비불 현상 (final consonant splits to next initial on vowel)", () => {
    expect(typeSequence(["ㅎ", "ㅏ", "ㄴ", "ㄱ", "ㅡ", "ㄹ"])).toBe("한글");
    expect(typeSequence(["ㄱ", "ㅏ", "ㄴ", "ㅏ"])).toBe("가나");
  });

  it("composes all compound final consonants (겹받침) and splits them on vowel", () => {
    // ㄺ: 닭
    expect(typeSequence(["ㄷ", "ㅏ", "ㄹ", "ㄱ"])).toBe("닭");
    // ㄵ + vowel splits ㄵ -> ㄴ + ㅈ: 안자
    expect(typeSequence(["ㅇ", "ㅏ", "ㄴ", "ㅈ", "ㅏ"])).toBe("안자");
    // ㄵ + ㅇ + ㅏ: 앉아
    expect(typeSequence(["ㅇ", "ㅏ", "ㄴ", "ㅈ", "ㅇ", "ㅏ"])).toBe("앉아");
    // ㅄ: 값
    expect(typeSequence(["ㄱ", "ㅏ", "ㅂ", "ㅅ"])).toBe("값");
    // ㄶ + vowel splits ㄶ -> ㄴ + ㅎ: 안하, and with ㅇ: 않아
    expect(typeSequence(["ㅇ", "ㅏ", "ㄴ", "ㅎ", "ㅏ"])).toBe("안하");
    expect(typeSequence(["ㅇ", "ㅏ", "ㄴ", "ㅎ", "ㅇ", "ㅏ"])).toBe("않아");
  });

  it("composes compound vowels (복합 모음)", () => {
    expect(typeSequence(["ㅇ", "ㅗ", "ㅏ", "ㅅ", "ㅅ", "ㅇ", "ㅓ"], true)).toBe("왔어");
    expect(typeSequence(["ㅇ", "ㅜ", "ㅓ"])).toBe("워");
    expect(typeSequence(["ㅇ", "ㅡ", "ㅣ"])).toBe("의");
  });

  it("supports double consonants via dedicated gestures and optional double-tap", () => {
    // Dedicated gesture
    expect(typeSequence(["ㅃ", "ㅏ", "ㄹ", "ㄹ", "ㅣ"])).toBe("빨리");
    // Optional double-tap shortcut
    expect(typeSequence(["ㅂ", "ㅂ", "ㅏ", "ㄹ", "ㄹ", "ㅣ"], true)).toBe("빨리");
  });

  it("supports jamo-level backspace decomposition, space, and clear", () => {
    const auto = new HangulAutomata();
    for (const s of ["ㅇ", "ㅏ", "ㄴ", "ㅈ"]) auto.input(s);
    expect(auto.getText()).toBe("앉");

    auto.backspace(); // ㄵ -> ㄴ
    expect(auto.getText()).toBe("안");

    auto.backspace(); // 안 -> 아
    expect(auto.getText()).toBe("아");

    auto.backspace(); // 아 -> ㅇ
    expect(auto.getText()).toBe("ㅇ");

    auto.backspace(); // ㅇ -> ""
    expect(auto.getText()).toBe("");

    for (const s of ["ㅇ", "ㅏ", "ㄴ", "space", "ㄴ", "ㅕ", "ㅇ"]) auto.input(s);
    expect(auto.getText()).toBe("안 녕");

    auto.input("clear");
    expect(auto.getText()).toBe("");
  });
});

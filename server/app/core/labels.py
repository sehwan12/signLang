"""Standard Korean fingerspelling label definitions (39 classes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LabelSpec:
    id: int
    symbol: str
    name: str
    category: str  # "consonant" | "vowel" | "control"


LABELS: List[LabelSpec] = [
    # Consonants (0 ~ 18) — including all 5 double consonants
    LabelSpec(0, "ㄱ", "기역", "consonant"),
    LabelSpec(1, "ㄲ", "쌍기역", "consonant"),
    LabelSpec(2, "ㄴ", "니은", "consonant"),
    LabelSpec(3, "ㄷ", "디귿", "consonant"),
    LabelSpec(4, "ㄸ", "쌍디귿", "consonant"),
    LabelSpec(5, "ㄹ", "리을", "consonant"),
    LabelSpec(6, "ㅁ", "미음", "consonant"),
    LabelSpec(7, "ㅂ", "비읍", "consonant"),
    LabelSpec(8, "ㅃ", "쌍비읍", "consonant"),
    LabelSpec(9, "ㅅ", "시옷", "consonant"),
    LabelSpec(10, "ㅇ", "이응", "consonant"),
    LabelSpec(11, "ㅈ", "지읒", "consonant"),
    LabelSpec(12, "ㅉ", "쌍지읒", "consonant"),
    LabelSpec(13, "ㅊ", "치읓", "consonant"),
    LabelSpec(14, "ㅋ", "키읔", "consonant"),
    LabelSpec(15, "ㅌ", "티읕", "consonant"),
    LabelSpec(16, "ㅍ", "피읖", "consonant"),
    LabelSpec(17, "ㅎ", "히읗", "consonant"),
    LabelSpec(38, "ㅆ", "쌍시옷", "consonant"),
    # Vowels (18 ~ 34) — preserving legacy 0..34 IDs for seamless compatibility
    LabelSpec(18, "ㅏ", "아", "vowel"),
    LabelSpec(19, "ㅑ", "야", "vowel"),
    LabelSpec(20, "ㅓ", "어", "vowel"),
    LabelSpec(21, "ㅕ", "여", "vowel"),
    LabelSpec(22, "ㅗ", "오", "vowel"),
    LabelSpec(23, "ㅛ", "요", "vowel"),
    LabelSpec(24, "ㅜ", "우", "vowel"),
    LabelSpec(25, "ㅠ", "유", "vowel"),
    LabelSpec(26, "ㅡ", "으", "vowel"),
    LabelSpec(27, "ㅣ", "이", "vowel"),
    LabelSpec(28, "ㅐ", "애", "vowel"),
    LabelSpec(29, "ㅒ", "얘", "vowel"),
    LabelSpec(30, "ㅔ", "에", "vowel"),
    LabelSpec(31, "ㅖ", "예", "vowel"),
    LabelSpec(32, "ㅚ", "외", "vowel"),
    LabelSpec(33, "ㅟ", "위", "vowel"),
    LabelSpec(34, "ㅢ", "의", "vowel"),
    # Controls (35 ~ 37)
    LabelSpec(35, "clear", "전체 삭제", "control"),
    LabelSpec(36, "space", "띄어쓰기", "control"),
    LabelSpec(37, "backspace", "한 글자 삭제", "control"),
]

LABEL_BY_ID: Dict[int, LabelSpec] = {spec.id: spec for spec in LABELS}
VALID_LABEL_IDS = set(LABEL_BY_ID.keys())

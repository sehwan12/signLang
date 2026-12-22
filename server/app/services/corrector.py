"""Korean sentence post-processing & optional Gemini API correction."""
from __future__ import annotations

import os
import re
from typing import Dict
import httpx


def rule_based_cleanup(text: str) -> str:
    """Normalize whitespace and trim extraneous jamo artifacts."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    # Remove accidental repeated punctuation/spaces
    cleaned = re.sub(r"\s+([,.?!])", r"\1", cleaned)
    return cleaned


async def correct_korean_text(text: str) -> Dict[str, str]:
    """Correct raw fingerspelled Korean text.

    Uses Gemini API when `GEMINI_API_KEY` is configured; otherwise gracefully
    falls back to deterministic rule-based cleanup.
    """
    base = rule_based_cleanup(text)
    if not base:
        return {"original": text, "corrected": "", "provider": "rule"}

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {
            "original": text,
            "corrected": base,
            "provider": "rule",
        }

    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    prompt = (
        "다음은 한국어 수어 지문자 인식으로 입력된 원문입니다. "
        "의미를 바꾸지 말고 띄어쓰기, 맞춤법, 명백한 자소 오타만 자연스럽게 교정하여 "
        "교정된 한국어 문장 한 줄만 출력하세요.\n\n"
        f"원문: {base}"
    )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            candidate = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if candidate:
                return {
                    "original": text,
                    "corrected": candidate,
                    "provider": f"gemini:{model}",
                }
    except Exception:
        pass

    return {
        "original": text,
        "corrected": base,
        "provider": "rule_fallback",
    }

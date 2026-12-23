const MAX_TEXT_LENGTH = 1000;

function ruleBasedCleanup(text) {
  return String(text || "")
    .slice(0, MAX_TEXT_LENGTH)
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\s+([,.?!])/g, "$1");
}

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");

  if (req.method !== "POST") {
    res.status(405).json({ error: "Method Not Allowed" });
    return;
  }

  const rawText = typeof req.body?.text === "string" ? req.body.text : "";
  if (rawText.length > MAX_TEXT_LENGTH) {
    res.status(400).json({ error: `문장은 최대 ${MAX_TEXT_LENGTH}자까지 교정할 수 있습니다.` });
    return;
  }

  const base = ruleBasedCleanup(rawText);
  if (!base) {
    res.status(200).json({ original: rawText, corrected: "", provider: "rule" });
    return;
  }

  const apiKey = (process.env.GEMINI_API_KEY || "").trim();
  if (!apiKey) {
    res.status(200).json({ original: rawText, corrected: base, provider: "rule" });
    return;
  }

  const model = process.env.GEMINI_MODEL || "gemini-2.0-flash";
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`;
  const prompt =
    "다음은 한국어 수어 지문자 인식으로 입력된 원문입니다. " +
    "의미를 바꾸지 말고 띄어쓰기, 맞춤법, 명백한 자소 오타만 자연스럽게 교정하여 " +
    "교정된 한국어 문장 한 줄만 출력하세요.\n\n" +
    `원문: ${base}`;

  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(8000),
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.1, maxOutputTokens: 256 },
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      const candidate = data?.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
      if (candidate) {
        res.status(200).json({
          original: rawText,
          corrected: candidate,
          provider: `gemini:${model}`,
        });
        return;
      }
    }
  } catch {
    // Fallback cleanly to rule-based cleanup without logging user text
  }

  res.status(200).json({
    original: rawText,
    corrected: base,
    provider: "rule_fallback",
  });
}

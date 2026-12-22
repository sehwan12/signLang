/** Web Speech API Korean TTS wrapper. */

export function isTtsSupported(): boolean {
  return typeof window !== "undefined" && "speechSynthesis" in window;
}

export function speakKorean(text: string, rate = 1.0): boolean {
  if (!isTtsSupported()) return false;
  const trimmed = text.trim();
  if (!trimmed) return false;

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(trimmed);
  utterance.lang = "ko-KR";
  utterance.rate = Math.min(2.0, Math.max(0.5, rate));

  const voices = window.speechSynthesis.getVoices();
  const koVoice = voices.find((v) => v.lang.toLowerCase().startsWith("ko"));
  if (koVoice) {
    utterance.voice = koVoice;
  }

  window.speechSynthesis.speak(utterance);
  return true;
}

export function stopSpeaking(): void {
  if (isTtsSupported()) {
    window.speechSynthesis.cancel();
  }
}

export function isSpeechSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance !== 'undefined'
  );
}

export function formatSignForSpeech(text: string): string {
  return text.replace(/_/g, ' ').trim();
}

export function speakText(
  text: string,
  options: { rate?: number; pitch?: number } = {}
): boolean {
  if (!isSpeechSupported()) return false;
  const cleaned = formatSignForSpeech(text);
  if (!cleaned) return false;

  try {
    window.speechSynthesis.cancel();
    const utterance = new window.SpeechSynthesisUtterance(cleaned);
    utterance.lang = 'en-IN';
    utterance.rate = options.rate ?? 1;
    utterance.pitch = options.pitch ?? 1;
    window.speechSynthesis.speak(utterance);
    return true;
  } catch {
    return false;
  }
}

export function stopSpeech(): void {
  if (!isSpeechSupported()) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // ignore speech cancel failures
  }
}

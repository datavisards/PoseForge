// Normalisation for coaching suggestion copy, whether it came from the
// suggestion agent or from the local analyzer fallback.
export const ensureTwoParagraphSuggestion = (rawText, fallbackText = "") => {
  const source = String(rawText || fallbackText || "")
    .replace(/\r\n/g, "\n")
    .replace(/[ \t]+/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  if (!source) return "";

  const paragraphs = source
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter(Boolean);

  if (paragraphs.length >= 2) {
    return `${paragraphs[0]}\n\n${paragraphs[1]}`;
  }

  const oneLine = paragraphs[0] || source;
  const sentences = (oneLine.match(/[^.!?]+[.!?]?/g) || [])
    .map((s) => s.trim())
    .filter(Boolean);

  if (sentences.length >= 2) {
    return `${sentences[0]}\n\n${sentences.slice(1).join(" ")}`;
  }

  return oneLine;
};

export const splitSuggestionSections = (text) => {
  const cleaned = String(text || "")
    .replace(/\r\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  if (!cleaned) {
    return { problem: "", suggestion: "" };
  }

  const stripLabel = (value) => String(value || "")
    .replace(/^(problem|issue)\s*:\s*/i, "")
    .replace(/^(suggestion|solution|fix)\s*:\s*/i, "")
    .trim();

  const paragraphs = cleaned
    .split(/\n\s*\n/)
    .map((part) => part.trim())
    .filter(Boolean);

  if (paragraphs.length >= 2) {
    return {
      problem: stripLabel(paragraphs[0]),
      suggestion: stripLabel(paragraphs.slice(1).join(" "))
    };
  }

  const sentences = (cleaned.match(/[^.!?]+[.!?]?/g) || [])
    .map((item) => item.trim())
    .filter(Boolean);

  if (sentences.length >= 2) {
    return {
      problem: stripLabel(sentences[0]),
      suggestion: stripLabel(sentences.slice(1).join(" "))
    };
  }

  return { problem: stripLabel(cleaned), suggestion: "" };
};

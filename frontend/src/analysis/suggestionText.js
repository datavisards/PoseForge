// Normalisation for coaching suggestion copy from the suggestion agent.
const SECTION_LABEL_RE = /^[*_#\s]*(problem|issue|the problem|suggestion|solution|fix|the fix)[*_\s]*:[*_\s]*/i;

const stripSectionLabel = (value) => String(value || "").replace(SECTION_LABEL_RE, "").trim();

const toParagraphs = (text) => String(text || "")
  .replace(/\r\n/g, "\n")
  .split(/\n\s*\n/)
  .map((p) => stripSectionLabel(p))
  .filter(Boolean);

// True when the text has a separate problem paragraph and fix paragraph.
// Agent replies that fail this (truncated, single paragraph) are discarded.
export const hasProblemAndFix = (text) => toParagraphs(text).length >= 2;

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

  const stripLabel = stripSectionLabel;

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

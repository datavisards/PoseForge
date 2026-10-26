// Thin client for the Groq-backed agent proxy exposed by server.js.
export const AI_AGENT_ENDPOINT = "/api/generate";

// Calls the Groq-backed agent proxy in server.js (POST /api/generate/:agent).
export const callAiAgent = async (agent, { systemPrompt, humanPrompt, history = [] }) => {
  const response = await fetch(`${AI_AGENT_ENDPOINT}/${agent}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      systemPrompt,
      humanPrompt,
      history: history.map((msg) => ({ role: msg.role, content: msg.content }))
    })
  });

  let payload = null;
  try {
    payload = await response.json();
  } catch (err) {
    payload = null;
  }

  if (!response.ok) {
    const error = new Error(payload?.error || `Agent request failed with status ${response.status}`);
    error.status = response.status;
    throw error;
  }

  return typeof payload?.content === "string" ? payload.content : "";
};

export const extractJsonObject = (text) => {
  const raw = String(text || "");
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/);
  const candidate = fenced ? fenced[1] : (raw.match(/\{[\s\S]*\}/) || [])[0];
  if (!candidate) return null;
  try {
    return JSON.parse(candidate.trim());
  } catch (err) {
    return null;
  }
};

// Shared cooldown so a rate-limited suggestion agent is not retried by every
// metric card at once.
let suggestionAgentBlockedUntil = 0;

export const isSuggestionAgentBlocked = () => Date.now() < suggestionAgentBlockedUntil;

export const blockSuggestionAgentFor = (ms) => {
  suggestionAgentBlockedUntil = Date.now() + ms;
};

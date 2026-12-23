// Thin client for the LiteLLM agent proxy exposed by server.py.
export const AI_AGENT_ENDPOINT = "/api/generate";

export const API_NOT_CONFIGURED = "API not configured. Add your API key and model in API settings.";

const AI_CONFIG_KEY = "poseforge.aiConfig";

export const getAiConfig = () => {
  try {
    const { apiKey = "", model = "" } = JSON.parse(localStorage.getItem(AI_CONFIG_KEY)) || {};
    return { apiKey, model };
  } catch (err) {
    return { apiKey: "", model: "" };
  }
};

export const saveAiConfig = ({ apiKey, model }) => {
  localStorage.setItem(AI_CONFIG_KEY, JSON.stringify({ apiKey: apiKey.trim(), model: model.trim() }));
};

export const isAiConfigured = () => {
  const { apiKey, model } = getAiConfig();
  return Boolean(apiKey && model);
};

// Calls the LiteLLM agent proxy in server.py (POST /api/generate/:agent).
export const callAiAgent = async (agent, { systemPrompt, humanPrompt, history = [] }) => {
  const { apiKey, model } = getAiConfig();
  if (!apiKey || !model) {
    const error = new Error(API_NOT_CONFIGURED);
    error.code = "api_not_configured";
    throw error;
  }

  const response = await fetch(`${AI_AGENT_ENDPOINT}/${agent}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      apiKey,
      model,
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
    const error = new Error(payload?.code === "api_not_configured"
      ? API_NOT_CONFIGURED
      : payload?.error || `Agent request failed with status ${response.status}`);
    error.status = response.status;
    error.code = payload?.code;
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

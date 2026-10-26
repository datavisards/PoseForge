require("dotenv").config();

const express = require("express");
const { ChatGroq } = require("@langchain/groq");
const {
  SystemMessage,
  HumanMessage,
  AIMessage,
} = require("@langchain/core/messages");

const app = express();
const port = Number(process.env.PORT) || 3001;

app.use(express.json({ limit: "1mb" }));

const agentSettings = {
  editing: {
    temperature: 0.3,
    maxTokens: 2048,
  },
  suggestion: {
    temperature: 0.2,
    maxTokens: 300,
  },
};

app.post("/api/generate/:agent", async (req, res) => {
  const settings = agentSettings[req.params.agent];

  if (!settings) {
    return res.status(404).json({
      error: "Unknown AI agent.",
    });
  }

  const apiKey = process.env.GROQ_API_KEY?.trim();

  if (!apiKey) {
    return res.status(500).json({
      error: "GROQ_API_KEY is not configured.",
    });
  }

  const {
    systemPrompt,
    humanPrompt,
    history = [],
  } = req.body || {};

  if (
    typeof systemPrompt !== "string" ||
    typeof humanPrompt !== "string"
  ) {
    return res.status(400).json({
      error: "systemPrompt and humanPrompt must be strings.",
    });
  }

  const historyMessages = Array.isArray(history)
    ? history.slice(-10).flatMap((msg) => {
        if (!msg || typeof msg.content !== "string") return [];

        return msg.role === "assistant"
          ? [new AIMessage(msg.content)]
          : [new HumanMessage(msg.content)];
      })
    : [];

  try {
    const chat = new ChatGroq({
      apiKey,
      model: process.env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b",
      temperature: settings.temperature,
      maxTokens: settings.maxTokens,
    });

    const response = await chat.invoke([
      new SystemMessage(systemPrompt),
      ...historyMessages,
      new HumanMessage(humanPrompt),
    ]);

    const content =
      typeof response.content === "string"
        ? response.content
        : Array.isArray(response.content)
        ? response.content
            .map((part) =>
              typeof part === "string" ? part : part.text || ""
            )
            .join("")
        : "";

    res.json({
      content,
    });
  } catch (err) {
    console.error("Groq Error:");
    console.error(err);

    const status = err.status || 500;

    res.status(status).json({
      error:
        err.message ||
        "Failed to generate response from Groq.",
    });
  }
});

app.listen(port, () => {
  console.log(`AI backend listening on http://localhost:${port}`);
});
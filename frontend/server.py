"""AI backend: POST /api/generate/:agent, routed through LiteLLM.

The client sends its own apiKey + model (LiteLLM "provider/model" string,
e.g. "groq/openai/gpt-oss-120b"), entered in the app's API settings popup.
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import litellm

AGENT_SETTINGS = {
    "editing": {"temperature": 0.3, "max_tokens": 2048},
    # Reasoning models spend part of this budget on hidden reasoning, so a
    # tight limit truncates the reply after the first paragraph.
    "suggestion": {"temperature": 0.2, "max_tokens": 1500},
}

MAX_BODY = 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        prefix = "/api/generate/"
        if not self.path.startswith(prefix):
            return self.send_json(404, {"error": "Not found."})
        agent = self.path[len(prefix):]
        settings = AGENT_SETTINGS.get(agent)
        if not settings:
            return self.send_json(404, {"error": "Unknown AI agent."})

        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self.send_json(413, {"error": "Request too large."})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self.send_json(400, {"error": "Invalid JSON."})

        api_key = str(body.get("apiKey") or "").strip()
        model = str(body.get("model") or "").strip()
        if not api_key or not model:
            return self.send_json(400, {"error": "API not configured.", "code": "api_not_configured"})

        system_prompt = body.get("systemPrompt")
        human_prompt = body.get("humanPrompt")
        if not isinstance(system_prompt, str) or not isinstance(human_prompt, str):
            return self.send_json(400, {"error": "systemPrompt and humanPrompt must be strings."})

        history = body.get("history") if isinstance(body.get("history"), list) else []
        messages = [{"role": "system", "content": system_prompt}]
        for msg in history[-10:]:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                role = "assistant" if msg.get("role") == "assistant" else "user"
                messages.append({"role": role, "content": msg["content"]})
        messages.append({"role": "user", "content": human_prompt})

        try:
            response = litellm.completion(model=model, api_key=api_key, messages=messages, **settings)
        except Exception as err:  # litellm maps provider errors to exceptions with status_code
            print(f"[{agent}] LiteLLM error: {err}")
            status = getattr(err, "status_code", None)
            status = status if isinstance(status, int) and 400 <= status < 600 else 500
            return self.send_json(status, {"error": str(err) or "Failed to generate response."})

        choice = response.choices[0]
        if choice.finish_reason == "length":
            print(f"[{agent}] reply truncated at max_tokens={settings['max_tokens']}")
        self.send_json(200, {"content": choice.message.content or ""})


if __name__ == "__main__":
    port = int(os.environ.get("SERVER_PORT") or 3001)
    print(f"AI backend listening on http://localhost:{port}")
    ThreadingHTTPServer(("", port), Handler).serve_forever()

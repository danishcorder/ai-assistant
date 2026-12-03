import os
import re
from typing import Any
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template_string, request
import requests

load_dotenv()

app = Flask(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9._/-]{2,100}$")
EXCLUDED_MODEL_KEYWORDS = (
    "whisper",
    "orpheus",
    "playai",
    "prompt-guard",
    "safeguard",
    "guard",
    "tts",
)

# Curated Groq free-tier conversational models (used as metadata & fallback)
CURATED_FREE_MODELS: list[dict[str, Any]] = [
    {
        "id": "openai/gpt-oss-120b",
        "name": "GPT-OSS 120B",
        "provider": "OpenAI",
        "context_window": 131072,
        "summary": "High-capacity open-weight reasoning model on Groq free tier",
    },
    {
        "id": "openai/gpt-oss-20b",
        "name": "GPT-OSS 20B",
        "provider": "OpenAI",
        "context_window": 131072,
        "summary": "Low-latency conversational model optimized for fast replies",
    },
    {
        "id": "llama-3.3-70b-versatile",
        "name": "Llama 3.3 70B Versatile",
        "provider": "Meta",
        "context_window": 131072,
        "summary": "General-purpose chat, analysis, and software engineering model",
    },
    {
        "id": "llama-3.1-8b-instant",
        "name": "Llama 3.1 8B Instant",
        "provider": "Meta",
        "context_window": 131072,
        "summary": "Lightweight, instant-response model for everyday tasks",
    },
    {
        "id": "qwen/qwen3-32b",
        "name": "Qwen 3 32B",
        "provider": "Qwen",
        "context_window": 131072,
        "summary": "Structured reasoning and technical synthesis model",
    },
    {
        "id": "meta-llama/llama-4-scout-17b-16e-instruct",
        "name": "Llama 4 Scout 17B",
        "provider": "Meta",
        "context_window": 131072,
        "summary": "Instruction-tuned conversational assistant model",
    },
]

CURATED_MAP = {m["id"]: m for m in CURATED_FREE_MODELS}


def get_groq_api_key() -> str:
    return os.environ.get("GROQ_API_KEY", "").strip()


def is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(keyword in lowered for keyword in EXCLUDED_MODEL_KEYWORDS)


def format_model_entry(raw_model: dict[str, Any]) -> dict[str, Any]:
    model_id = str(raw_model.get("id", "")).strip()
    curated = CURATED_MAP.get(model_id)
    if curated:
        return {
            **curated,
            "context_window": raw_model.get("context_window") or curated["context_window"],
            "live": True,
        }
    return {
        "id": model_id,
        "name": model_id,
        "provider": str(raw_model.get("owned_by") or "Groq"),
        "context_window": raw_model.get("context_window") or 8192,
        "summary": "Active conversational model available on Groq",
        "live": True,
    }


@app.get("/api/models")
def list_models():
    api_key = get_groq_api_key()
    if not api_key:
        return jsonify({
            "models": CURATED_FREE_MODELS,
            "source": "curated_fallback",
            "configured": False,
        })

    try:
        resp = requests.get(
            f"{GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if not resp.ok:
            return jsonify({
                "models": CURATED_FREE_MODELS,
                "source": "curated_fallback",
                "configured": True,
                "warning": f"Groq returned status {resp.status_code}",
            })

        payload = resp.json()
        raw_list = payload.get("data", [])
        live_models = [
            format_model_entry(item)
            for item in raw_list
            if isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and is_chat_model(item["id"])
        ]

        curated_order = {m["id"]: idx for idx, m in enumerate(CURATED_FREE_MODELS)}
        live_models.sort(key=lambda m: (curated_order.get(m["id"], 999), m["id"]))

        return jsonify({
            "models": live_models or CURATED_FREE_MODELS,
            "source": "groq_live" if live_models else "curated_fallback",
            "configured": True,
        })
    except requests.RequestException:
        return jsonify({
            "models": CURATED_FREE_MODELS,
            "source": "curated_fallback",
            "configured": True,
        })


@app.post("/api/chat")
def chat():
    api_key = get_groq_api_key()
    if not api_key:
        return jsonify({
            "error": "GROQ_API_KEY is not configured on the server."
        }), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON request body."}), 400

    model = str(data.get("model", "openai/gpt-oss-120b")).strip()
    if not MODEL_ID_PATTERN.match(model):
        return jsonify({"error": "Invalid model identifier."}), 400

    raw_messages = data.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) == 0:
        return jsonify({"error": "Messages must be a non-empty list."}), 400

    sanitized_messages: list[dict[str, str]] = []
    system_prompt = str(data.get("system_prompt") or "").strip()
    if system_prompt:
        sanitized_messages.append({"role": "system", "content": system_prompt[:2000]})
    else:
        sanitized_messages.append({
            "role": "system",
            "content": (
                "You are a helpful, concise, and professional AI assistant. "
                "Provide clear, accurate, and well-structured responses in English."
            ),
        })

    for msg in raw_messages[-30:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            trimmed = content.strip()
            if trimmed:
                sanitized_messages.append({"role": role, "content": trimmed[:12000]})

    if not any(m["role"] == "user" for m in sanitized_messages):
        return jsonify({"error": "At least one user message is required."}), 400

    try:
        temperature = float(data.get("temperature", 0.7))
        temperature = max(0.0, min(1.5, temperature))
    except (TypeError, ValueError):
        temperature = 0.7

    try:
        resp = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": sanitized_messages,
                "temperature": temperature,
                "max_tokens": 2048,
            },
            timeout=45,
        )

        body = resp.json() if resp.content else {}
        if not resp.ok:
            err_msg = (
                body.get("error", {}).get("message")
                if isinstance(body.get("error"), dict)
                else f"Groq API error ({resp.status_code})"
            )
            return jsonify({"error": err_msg}), resp.status_code

        choices = body.get("choices") or []
        reply = ""
        if choices and isinstance(choices[0], dict):
            reply = str(choices[0].get("message", {}).get("content") or "").strip()

        return jsonify({
            "reply": reply,
            "model": body.get("model", model),
            "usage": body.get("usage", {}),
        })
    except requests.Timeout:
        return jsonify({"error": "Request timed out. Please try again."}), 504
    except requests.RequestException as exc:
        return jsonify({"error": f"Network error contacting Groq: {exc}"}), 502


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Groq AI Assistant</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #ea580c;
      --accent-hover: #c2410c;
      --user-bg: #0f172a;
      --user-text: #ffffff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100dvh;
      -webkit-font-smoothing: antialiased;
    }
    header {
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
    }
    .header-inner {
      max-width: 960px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand {
      font-weight: 700;
      font-size: 18px;
      letter-spacing: -0.02em;
      white-space: nowrap;
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    select, button {
      font: inherit;
      font-size: 13px;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      background: var(--surface);
      color: var(--text);
    }
    select { max-width: 280px; }
    button { cursor: pointer; font-weight: 500; transition: background 0.15s ease; }
    button:hover { background: #f1f5f9; }
    .new-chat-btn {
      background: var(--text);
      color: #ffffff;
      border-color: var(--text);
      font-weight: 600;
    }
    .new-chat-btn:hover { background: #1e293b; }
    main {
      flex: 1;
      overflow-y: auto;
      padding: 28px 16px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      max-width: 820px;
      width: 100%;
      margin: 0 auto;
    }
    .empty {
      margin: auto;
      text-align: center;
      max-width: 560px;
    }
    .empty h1 {
      color: var(--text);
      margin: 0 0 10px;
      font-size: 28px;
      letter-spacing: -0.02em;
    }
    .empty p {
      margin: 0;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.6;
    }
    .starters {
      margin-top: 28px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 12px;
      text-align: left;
    }
    .starter-btn {
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: #334155;
      font-size: 13px;
      line-height: 1.5;
      text-align: left;
    }
    .starter-btn:hover {
      border-color: #cbd5e1;
      background: var(--surface);
      color: var(--text);
    }
    .msg-group {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .msg-group.user { align-items: flex-end; }
    .msg-group.assistant { align-items: flex-start; }
    .msg-meta {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
      font-family: "JetBrains Mono", monospace;
    }
    .copy-btn {
      border: none;
      background: transparent;
      padding: 2px 6px;
      font-size: 11px;
      color: var(--muted);
      border-radius: 4px;
    }
    .copy-btn:hover { background: #e2e8f0; color: var(--text); }
    .msg {
      padding: 12px 16px;
      border-radius: 14px;
      max-width: 85%;
      line-height: 1.65;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 15px;
    }
    .msg.user {
      background: var(--user-bg);
      color: var(--user-text);
    }
    .msg.assistant {
      background: var(--surface);
      border: 1px solid var(--border);
    }
    footer {
      background: var(--bg);
      padding: 8px 16px 20px;
    }
    form {
      max-width: 820px;
      margin: 0 auto;
      display: flex;
      gap: 8px;
      align-items: flex-end;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 8px;
    }
    form:focus-within { border-color: var(--accent); }
    textarea {
      flex: 1;
      font: inherit;
      font-size: 15px;
      padding: 8px 12px;
      border: none;
      background: transparent;
      resize: none;
      min-height: 40px;
      max-height: 160px;
      outline: none;
    }
    .send-btn {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
      font-weight: 600;
      padding: 0 18px;
      height: 40px;
      border-radius: 10px;
    }
    .send-btn:hover { background: var(--accent-hover); }
    .send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .error-banner {
      background: #fef2f2;
      color: #b91c1c;
      border: 1px solid #fecaca;
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">Groq Assistant</div>
      <div class="controls">
        <select id="modelSelect" aria-label="Select Groq model"></select>
        <button type="button" class="new-chat-btn" id="clearBtn">New Chat</button>
      </div>
    </div>
  </header>
  <main id="chatFeed">
    <div class="empty" id="emptyState">
      <h1>Fast conversational AI on Groq</h1>
      <p>Select an available model above to draft content, analyze problems, or write code.</p>
      <div class="starters" id="starterGrid"></div>
    </div>
  </main>
  <footer>
    <form id="chatForm">
      <textarea id="promptInput" rows="1" placeholder="Ask a question or give a task..."></textarea>
      <button type="submit" class="send-btn" id="sendBtn">Send</button>
    </form>
  </footer>

  <script>
    const STARTERS = [
      "Summarize the key trade-offs between REST and GraphQL for a startup API.",
      "Draft a concise, professional follow-up email after a product demo.",
      "Explain how Groq LPU architecture achieves low-latency inference.",
      "Write a clean Python helper function to retry failed HTTP requests with backoff."
    ];

    const modelSelect = document.getElementById("modelSelect");
    const chatFeed = document.getElementById("chatFeed");
    const emptyState = document.getElementById("emptyState");
    const starterGrid = document.getElementById("starterGrid");
    const chatForm = document.getElementById("chatForm");
    const promptInput = document.getElementById("promptInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearBtn = document.getElementById("clearBtn");

    let messages = [];
    let isLoading = false;

    STARTERS.forEach((text) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-btn";
      btn.textContent = text;
      btn.addEventListener("click", () => sendMessage(text));
      starterGrid.appendChild(btn);
    });

    async function loadModels() {
      try {
        const res = await fetch("/api/models");
        const data = await res.json();
        modelSelect.textContent = "";
        (data.models || []).forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.name === m.id ? m.id : m.name + " (" + m.id + ")";
          modelSelect.appendChild(opt);
        });
      } catch (err) {
        const opt = document.createElement("option");
        opt.value = "openai/gpt-oss-120b";
        opt.textContent = "GPT-OSS 120B (openai/gpt-oss-120b)";
        modelSelect.appendChild(opt);
      }
    }

    function appendMessage(role, content, modelName, tokens) {
      if (emptyState && emptyState.parentNode) {
        emptyState.remove();
      }
      const group = document.createElement("div");
      group.className = "msg-group " + role;

      if (role === "assistant" && modelName) {
        const meta = document.createElement("div");
        meta.className = "msg-meta";
        const label = document.createElement("span");
        label.textContent = tokens ? modelName + " · " + tokens.toLocaleString() + " tokens" : modelName;
        meta.appendChild(label);

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "copy-btn";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(content);
            copyBtn.textContent = "Copied";
            setTimeout(() => { copyBtn.textContent = "Copy"; }, 1600);
          } catch (e) {}
        });
        meta.appendChild(copyBtn);
        group.appendChild(meta);
      }

      const bubble = document.createElement("div");
      bubble.className = "msg " + role;
      bubble.textContent = content;
      group.appendChild(bubble);

      chatFeed.appendChild(group);
      chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function showError(text) {
      const div = document.createElement("div");
      div.className = "error-banner";
      div.textContent = text;
      chatFeed.appendChild(div);
      chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    async function sendMessage(overrideText) {
      const text = (typeof overrideText === "string" ? overrideText : promptInput.value).trim();
      if (!text || isLoading) return;

      isLoading = true;
      sendBtn.disabled = true;
      if (typeof overrideText !== "string") {
        promptInput.value = "";
        promptInput.style.height = "auto";
      }

      messages.push({ role: "user", content: text });
      appendMessage("user", text);

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: modelSelect.value,
            messages: messages
          })
        });
        const data = await res.json();
        if (!res.ok) {
          showError(data.error || "Request failed.");
          messages.pop();
        } else {
          const reply = data.reply || "(No response)";
          messages.push({ role: "assistant", content: reply });
          appendMessage("assistant", reply, data.model || modelSelect.value, data.usage && data.usage.total_tokens);
        }
      } catch (err) {
        showError("Could not reach server. Please try again.");
        messages.pop();
      } finally {
        isLoading = false;
        sendBtn.disabled = false;
        promptInput.focus();
      }
    }

    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendMessage();
    });

    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    promptInput.addEventListener("input", () => {
      promptInput.style.height = "auto";
      promptInput.style.height = Math.min(promptInput.scrollHeight, 160) + "px";
    });

    clearBtn.addEventListener("click", () => {
      messages = [];
      chatFeed.textContent = "";
      chatFeed.appendChild(emptyState);
      promptInput.focus();
    });

    loadModels();
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(HTML_TEMPLATE)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

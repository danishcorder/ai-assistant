import 'dotenv/config';
import express, { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const GROQ_BASE_URL = 'https://api.groq.com/openai/v1';
const MODEL_ID_PATTERN = /^[a-zA-Z0-9._/-]{2,100}$/;
const EXCLUDED_KEYWORDS = [
  'whisper',
  'orpheus',
  'playai',
  'prompt-guard',
  'safeguard',
  'guard',
  'tts',
];

export interface GroqModelInfo {
  id: string;
  name: string;
  provider: string;
  context_window: number;
  summary: string;
  live?: boolean;
}

const CURATED_FREE_MODELS: GroqModelInfo[] = [
  {
    id: 'openai/gpt-oss-120b',
    name: 'GPT-OSS 120B',
    provider: 'OpenAI',
    context_window: 131072,
    summary: 'High-capacity open-weight reasoning model on Groq free tier',
  },
  {
    id: 'openai/gpt-oss-20b',
    name: 'GPT-OSS 20B',
    provider: 'OpenAI',
    context_window: 131072,
    summary: 'Ultra-fast ~1,000 tok/s conversational model',
  },
  {
    id: 'llama-3.3-70b-versatile',
    name: 'Llama 3.3 70B Versatile',
    provider: 'Meta',
    context_window: 131072,
    summary: 'Strong general-purpose multilingual chat & coding model',
  },
  {
    id: 'llama-3.1-8b-instant',
    name: 'Llama 3.1 8B Instant',
    provider: 'Meta',
    context_window: 131072,
    summary: 'Lightweight, low-latency instant responses',
  },
  {
    id: 'qwen/qwen3-32b',
    name: 'Qwen 3 32B',
    provider: 'Qwen',
    context_window: 131072,
    summary: 'Strong multilingual & structured reasoning model',
  },
  {
    id: 'meta-llama/llama-4-scout-17b-16e-instruct',
    name: 'Llama 4 Scout 17B',
    provider: 'Meta',
    context_window: 131072,
    summary: 'Fast instruction-tuned conversational model',
  },
];

const CURATED_MAP = new Map(CURATED_FREE_MODELS.map((m) => [m.id, m]));

function getGroqApiKey(): string {
  return (process.env.GROQ_API_KEY || '').trim();
}

function isChatModel(modelId: string): boolean {
  const lower = modelId.toLowerCase();
  return !EXCLUDED_KEYWORDS.some((kw) => lower.includes(kw));
}

interface RawGroqModel {
  id?: string;
  owned_by?: string;
  context_window?: number;
}

function formatModel(raw: RawGroqModel): GroqModelInfo {
  const id = String(raw.id || '').trim();
  const curated = CURATED_MAP.get(id);
  if (curated) {
    return {
      ...curated,
      context_window: raw.context_window || curated.context_window,
      live: true,
    };
  }
  return {
    id,
    name: id,
    provider: String(raw.owned_by || 'Groq'),
    context_window: raw.context_window || 8192,
    summary: 'Active chat model available on your Groq account',
    live: true,
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/models', async (_req: Request, res: Response) => {
    const apiKey = getGroqApiKey();
    if (!apiKey) {
      res.json({
        models: CURATED_FREE_MODELS,
        source: 'curated_fallback',
        configured: false,
      });
      return;
    }

    try {
      const response = await fetch(`${GROQ_BASE_URL}/models`, {
        headers: { Authorization: `Bearer ${apiKey}` },
        signal: AbortSignal.timeout(15000),
      });

      if (!response.ok) {
        res.json({
          models: CURATED_FREE_MODELS,
          source: 'curated_fallback',
          configured: true,
          warning: `Groq returned status ${response.status}`,
        });
        return;
      }

      const payload = (await response.json()) as { data?: RawGroqModel[] };
      const rawList = Array.isArray(payload.data) ? payload.data : [];

      const liveModels = rawList
        .filter((item) => item && typeof item.id === 'string' && isChatModel(item.id))
        .map(formatModel);

      const orderMap = new Map(CURATED_FREE_MODELS.map((m, idx) => [m.id, idx]));
      liveModels.sort((a, b) => {
        const orderA = orderMap.get(a.id) ?? 999;
        const orderB = orderMap.get(b.id) ?? 999;
        if (orderA !== orderB) return orderA - orderB;
        return a.id.localeCompare(b.id);
      });

      res.json({
        models: liveModels.length > 0 ? liveModels : CURATED_FREE_MODELS,
        source: liveModels.length > 0 ? 'groq_live' : 'curated_fallback',
        configured: true,
      });
    } catch {
      res.json({
        models: CURATED_FREE_MODELS,
        source: 'curated_fallback',
        configured: true,
      });
    }
  });

  app.post('/api/chat', async (req: Request, res: Response) => {
    const apiKey = getGroqApiKey();
    if (!apiKey) {
      res.status(503).json({
        error: 'GROQ_API_KEY is not configured in environment secrets yet. Add GROQ_API_KEY in Secrets to enable live chat.',
      });
      return;
    }

    const body = req.body as {
      model?: unknown;
      messages?: unknown;
      system_prompt?: unknown;
      temperature?: unknown;
    };

    const model = typeof body?.model === 'string' ? body.model.trim() : 'openai/gpt-oss-120b';
    if (!MODEL_ID_PATTERN.test(model)) {
      res.status(400).json({ error: 'Invalid model identifier.' });
      return;
    }

    if (!Array.isArray(body?.messages) || body.messages.length === 0) {
      res.status(400).json({ error: 'Messages must be a non-empty list.' });
      return;
    }

    const systemPrompt =
      typeof body.system_prompt === 'string' && body.system_prompt.trim()
        ? body.system_prompt.trim().slice(0, 2000)
        : 'You are a helpful, concise, and professional AI assistant. Provide clear, accurate, and well-structured responses in English.';

    const sanitizedMessages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
      { role: 'system', content: systemPrompt },
    ];

    for (const item of body.messages.slice(-30)) {
      if (!item || typeof item !== 'object') continue;
      const role = (item as { role?: unknown }).role;
      const content = (item as { content?: unknown }).content;
      if ((role === 'user' || role === 'assistant') && typeof content === 'string') {
        const trimmed = content.trim();
        if (trimmed) {
          sanitizedMessages.push({ role, content: trimmed.slice(0, 12000) });
        }
      }
    }

    if (!sanitizedMessages.some((m) => m.role === 'user')) {
      res.status(400).json({ error: 'At least one user message is required.' });
      return;
    }

    const rawTemp = Number(body.temperature);
    const temperature = Number.isFinite(rawTemp) ? Math.max(0, Math.min(1.5, rawTemp)) : 0.7;

    try {
      const response = await fetch(`${GROQ_BASE_URL}/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model,
          messages: sanitizedMessages,
          temperature,
          max_tokens: 2048,
        }),
        signal: AbortSignal.timeout(45000),
      });

      const data = (await response.json().catch(() => ({}))) as {
        error?: { message?: string };
        choices?: Array<{ message?: { content?: string } }>;
        model?: string;
        usage?: Record<string, number>;
      };

      if (!response.ok) {
        const errMsg = data?.error?.message || `Groq API error (${response.status})`;
        res.status(response.status).json({ error: errMsg });
        return;
      }

      const reply = (data.choices?.[0]?.message?.content || '').trim();
      res.json({
        reply,
        model: data.model || model,
        usage: data.usage || {},
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Network error';
      res.status(502).json({ error: `Failed to reach Groq API: ${message}` });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const PORT = Number(process.env.PORT) || 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();

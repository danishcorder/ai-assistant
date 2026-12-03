import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Check,
  Copy,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';

interface GroqModel {
  id: string;
  name: string;
  provider: string;
  context_window: number;
  summary: string;
  live?: boolean;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  model?: string;
  tokens?: number;
}

type ActiveTab = 'chat' | 'models';

const STARTER_PROMPTS = [
  'Summarize the key trade-offs between REST and GraphQL for a startup API.',
  'Draft a concise, professional follow-up email after a product demo.',
  'Explain how Groq LPU architecture achieves low-latency inference.',
  'Write a clean Python helper function to retry failed HTTP requests with backoff.',
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [models, setModels] = useState<GroqModel[]>([]);
  const [modelSource, setModelSource] = useState<'groq_live' | 'curated_fallback'>('curated_fallback');
  const [isKeyConfigured, setIsKeyConfigured] = useState<boolean>(true);
  const [selectedModel, setSelectedModel] = useState<string>('openai/gpt-oss-120b');
  const [loadingModels, setLoadingModels] = useState<boolean>(true);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState<string>('');
  const [isSending, setIsSending] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const feedEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  async function fetchModels() {
    setLoadingModels(true);
    try {
      const res = await fetch('/api/models');
      const data = await res.json();
      const list: GroqModel[] = Array.isArray(data.models) ? data.models : [];
      setModels(list);
      setModelSource(data.source === 'groq_live' ? 'groq_live' : 'curated_fallback');
      setIsKeyConfigured(Boolean(data.configured));
      if (list.length > 0 && !list.some((m) => m.id === selectedModel)) {
        setSelectedModel(list[0].id);
      }
    } catch {
      setErrorMessage('Could not load available Groq models.');
    } finally {
      setLoadingModels(false);
    }
  }

  useEffect(() => {
    fetchModels();
  }, []);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isSending]);

  async function handleSend(promptOverride?: string) {
    const text = (promptOverride ?? input).trim();
    if (!text || isSending) return;

    setErrorMessage(null);
    const userMsg: ChatMessage = {
      id: `${Date.now()}-user`,
      role: 'user',
      content: text,
    };

    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    if (!promptOverride) {
      setInput('');
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
    }
    setIsSending(true);

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: selectedModel,
          messages: nextHistory.map((m) => ({ role: m.role, content: m.content })),
        }),
      });
      const data = await res.json();

      if (!res.ok) {
        setErrorMessage(data.error || 'Request failed. Please try again.');
      } else {
        const assistantMsg: ChatMessage = {
          id: `${Date.now()}-assistant`,
          role: 'assistant',
          content: data.reply || 'No response received.',
          model: data.model || selectedModel,
          tokens: data.usage?.total_tokens,
        };
        setMessages((prev) => [...prev, assistantMsg]);
      }
    } catch {
      setErrorMessage('Network error while contacting the assistant.');
    } finally {
      setIsSending(false);
    }
  }

  function handleResetChat() {
    setMessages([]);
    setErrorMessage(null);
    textareaRef.current?.focus();
  }

  async function handleCopy(text: string, id: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Clipboard blocked
    }
  }

  const activeModelMeta = models.find((m) => m.id === selectedModel);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Three-Zone Top Navigation */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-5xl mx-auto flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setActiveTab('chat')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Groq Assistant
          </button>

          <nav className="flex items-center gap-6 text-sm font-medium" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => setActiveTab('chat')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'chat'
                  ? 'border-orange-600 text-slate-900'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              Chat
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('models')}
              className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'models'
                  ? 'border-orange-600 text-slate-900'
                  : 'border-transparent text-slate-600 hover:text-slate-900'
              }`}
            >
              Models
            </button>
          </nav>

          <button
            type="button"
            onClick={handleResetChat}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>New Chat</span>
          </button>
        </div>
      </header>

      {activeTab === 'chat' && (
        <div className="flex-1 flex flex-col max-w-4xl w-full mx-auto px-4 sm:px-6">
          {/* Model Selector Bar */}
          <div className="py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3 min-w-0">
              <label htmlFor="model-select" className="text-xs font-medium text-slate-500 whitespace-nowrap">
                Model
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={loadingModels}
                className="bg-white border border-slate-200 rounded-lg px-3 py-2 text-sm font-medium text-slate-900 focus:outline-none focus:border-orange-600 max-w-xs sm:max-w-sm truncate"
              >
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name === model.id ? model.id : `${model.name} (${model.id})`}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={fetchModels}
                title="Refresh available models"
                className="p-2 text-slate-500 hover:text-slate-900 bg-white border border-slate-200 rounded-lg transition-colors cursor-pointer"
              >
                <RefreshCw className={`w-4 h-4 ${loadingModels ? 'animate-spin' : ''}`} />
              </button>
            </div>

            {activeModelMeta && (
              <div className="flex items-center gap-2 text-xs text-slate-500 tabular-nums">
                <span>{activeModelMeta.provider}</span>
                <span aria-hidden="true">·</span>
                <span>{activeModelMeta.context_window.toLocaleString()} ctx</span>
                <span aria-hidden="true">·</span>
                <span>{modelSource === 'groq_live' ? 'Live catalog' : 'Free-tier catalog'}</span>
              </div>
            )}
          </div>

          {!isKeyConfigured && (
            <div className="mt-4 px-4 py-3 bg-white border border-amber-200 rounded-lg text-xs text-amber-800">
              Configure <code className="font-mono font-medium">GROQ_API_KEY</code> in your environment secrets to enable live responses.
            </div>
          )}

          {/* Conversation Feed */}
          <main className="flex-1 py-6 flex flex-col gap-5 overflow-y-auto">
            {messages.length === 0 ? (
              <div className="my-auto py-12 max-w-xl mx-auto text-center">
                <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 text-balance">
                  Fast conversational AI on Groq
                </h1>
                <p className="mt-3 text-sm text-slate-600 leading-relaxed">
                  Select any available free-tier model above to draft content, analyze technical trade-offs, or write clean code.
                </p>

                <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 gap-3 text-left">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSend(prompt)}
                      className="p-3.5 bg-white border border-slate-200 rounded-xl text-sm text-slate-700 hover:border-slate-300 hover:text-slate-900 transition-colors cursor-pointer"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
                >
                  {msg.role === 'assistant' && msg.model && (
                    <div className="mb-1.5 flex items-center gap-2 text-xs text-slate-500 tabular-nums">
                      <span className="font-mono">{msg.model}</span>
                      {typeof msg.tokens === 'number' && msg.tokens > 0 && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span>{msg.tokens.toLocaleString()} tokens</span>
                        </>
                      )}
                      <button
                        type="button"
                        onClick={() => handleCopy(msg.content, msg.id)}
                        className="ml-1 inline-flex items-center gap-1 text-slate-400 hover:text-slate-700 cursor-pointer"
                        title="Copy reply"
                      >
                        {copiedId === msg.id ? (
                          <Check className="w-3 h-3 text-emerald-600" />
                        ) : (
                          <Copy className="w-3 h-3" />
                        )}
                      </button>
                    </div>
                  )}
                  <div
                    className={`max-w-[85%] rounded-2xl px-4 py-3 text-[15px] leading-relaxed whitespace-pre-wrap break-words ${
                      msg.role === 'user'
                        ? 'bg-slate-900 text-white'
                        : 'bg-white border border-slate-200 text-slate-900'
                    }`}
                  >
                    {msg.content}
                  </div>
                </div>
              ))
            )}

            {isSending && (
              <div className="flex flex-col items-start">
                <div className="mb-1.5 text-xs text-slate-500 font-mono">{selectedModel}</div>
                <div className="bg-white border border-slate-200 rounded-2xl px-4 py-3 text-sm text-slate-500">
                  Thinking...
                </div>
              </div>
            )}

            {errorMessage && (
              <div className="px-4 py-3 bg-red-50 border border-red-200 rounded-xl text-sm text-red-700">
                {errorMessage}
              </div>
            )}

            <div ref={feedEndRef} />
          </main>

          {/* Message Composer */}
          <div className="sticky bottom-0 bg-slate-50 pt-2 pb-5">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSend();
              }}
              className="bg-white border border-slate-200 rounded-2xl p-2 flex items-end gap-2 focus-within:border-orange-600 transition-colors"
            >
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  e.target.style.height = 'auto';
                  e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                placeholder="Ask a question or give a task..."
                className="flex-1 bg-transparent px-3 py-2 text-[15px] text-slate-900 placeholder:text-slate-400 resize-none focus:outline-none max-h-40"
              />
              <button
                type="submit"
                disabled={isSending || !input.trim()}
                aria-label="Send message"
                className="h-10 px-4 rounded-xl bg-orange-600 text-white font-medium text-sm hover:bg-orange-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
              >
                <ArrowUp className="w-4 h-4" />
                <span>Send</span>
              </button>
            </form>
          </div>
        </div>
      )}

      {activeTab === 'models' && (
        <main className="flex-1 max-w-5xl w-full mx-auto px-6 py-8">
          <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-slate-200">
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-slate-900">
                Available Groq Models
              </h1>
              <p className="mt-1.5 text-sm text-slate-600">
                Conversational language models available on the Groq free tier, synced dynamically when an API key is configured.
              </p>
            </div>
            <button
              type="button"
              onClick={fetchModels}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-white border border-slate-200 rounded-lg hover:bg-slate-100 transition-colors cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? 'animate-spin' : ''}`} />
              <span>Sync Models</span>
            </button>
          </div>

          <div className="mt-6 bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 text-xs font-medium text-slate-500 bg-slate-50">
                    <th className="py-3 px-4">Model</th>
                    <th className="py-3 px-4">Model ID</th>
                    <th className="py-3 px-4">Provider</th>
                    <th className="py-3 px-4 text-right">Context</th>
                    <th className="py-3 px-4 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 text-sm">
                  {models.map((model) => (
                    <tr key={model.id} className="hover:bg-slate-50 transition-colors">
                      <td className="py-3.5 px-4">
                        <div className="font-semibold text-slate-900">{model.name}</div>
                        <div className="text-xs text-slate-500 mt-0.5">{model.summary}</div>
                      </td>
                      <td className="py-3.5 px-4 font-mono text-xs text-slate-700">{model.id}</td>
                      <td className="py-3.5 px-4 text-slate-600">{model.provider}</td>
                      <td className="py-3.5 px-4 text-right font-mono tabular-nums text-xs text-slate-700">
                        {model.context_window.toLocaleString()}
                      </td>
                      <td className="py-3.5 px-4 text-right">
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedModel(model.id);
                            setActiveTab('chat');
                          }}
                          className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                            selectedModel === model.id
                              ? 'bg-orange-600 text-white'
                              : 'bg-slate-100 text-slate-800 hover:bg-slate-200'
                          }`}
                        >
                          {selectedModel === model.id ? 'Selected' : 'Use in Chat'}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </main>
      )}
    </div>
  );
}

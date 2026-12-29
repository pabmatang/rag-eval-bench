export function toPercentValue(value: number): number {
  if (!Number.isFinite(value)) return 0;
  // Backend RAG metrics are normally 0..1; safeguard if already 0..100
  const scaled = value > 1 ? value : value * 100;
  return Math.max(0, Math.min(100, scaled));
}

export function formatPercent(value: number, decimals = 1): string {
  const pct = toPercentValue(value);
  return `${pct.toFixed(decimals)}%`;
}

export function formatUsd(value: number, decimals?: number): string {
  if (!Number.isFinite(value)) return '$0.00';
  if (value === 0) return '$0.00';
  if (decimals !== undefined) {
    return `$${value.toFixed(decimals)}`;
  }
  if (value < 0.001) return `$${value.toFixed(6)}`;
  if (value < 0.1) return `$${value.toFixed(4)}`;
  if (value < 100) return `$${value.toFixed(2)}`;
  return `$${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function formatMonthlyCost(value: number): string {
  if (!Number.isFinite(value) || value === 0) return '$0.00';
  if (value < 1) return `$${value.toFixed(3)}`;
  return `$${value.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function formatLatency(ms: number): string {
  if (!Number.isFinite(ms)) return '—';
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const exp = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const val = bytes / Math.pow(1024, exp);
  return `${val < 10 && exp > 0 ? val.toFixed(1) : Math.round(val)} ${units[exp]}`;
}

export function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return '0';
  return n.toLocaleString('es-ES');
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString('es-ES', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

const FRIENDLY_MODEL_NAMES: Record<string, string> = {
  '@cf/meta/llama-3.3-70b-instruct-fp8-fast': 'Llama 3.3 70B · Workers AI',
  '@cf/meta/llama-3.1-8b-instruct-fast': 'Llama 3.1 8B · Workers AI',
  'qwen/qwen3.8-27b': 'Qwen 3.8 27B · Groq',
  'openai/gpt-oss-120b': 'GPT-OSS 120B · Groq',
  'gemini-3.5-flash-lite': 'Gemini Flash-Lite · Google',
  'gemini-flash-lite-latest': 'Gemini Flash-Lite · Google',
  'gpt-4o-mini': 'GPT-4o mini · OpenAI',
  'gpt-4o': 'GPT-4o · OpenAI',
  'llama3.2:3b': 'Llama 3.2 3B · Ollama',
  'qwen2.5:7b': 'Qwen 2.5 7B · Ollama',
  'mock-rag-pro': 'Mock RAG Pro',
  'mock-rag-fast': 'Mock RAG Fast',
  'mock-local-llama': 'Mock Local Llama',
};

export function formatShortModel(modelId: string): string {
  if (FRIENDLY_MODEL_NAMES[modelId]) return FRIENDLY_MODEL_NAMES[modelId];
  const parts = modelId.split('/');
  return parts[parts.length - 1] || modelId;
}

export function getSearchModeLabel(mode: string): string {
  switch (mode) {
    case 'hybrid':
      return 'RAG Híbrido (RRF)';
    case 'vector':
      return 'Vectorial';
    case 'lexical':
      return 'Léxico (BM25)';
    default:
      return mode;
  }
}

export function getProviderKind(provider: string, isLocal?: boolean): 'local' | 'mock' | 'api' {
  const p = provider.toLowerCase();
  if (p.includes('mock') || p.includes('demo') || p.includes('simulat')) return 'mock';
  if (isLocal || p.includes('ollama') || p.includes('local') || p.includes('vllm')) return 'local';
  return 'api';
}

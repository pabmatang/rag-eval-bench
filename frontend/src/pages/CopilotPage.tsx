import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Coins,
  Cpu,
  FileSearch,
  Filter,
  Loader2,
  MessageSquareText,
  Send,
  ShieldCheck,
  Sparkles,
  Timer,
  Trash2,
  X,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type {
  ChatQueryResponse,
  Citation,
  DocumentResponse,
  ModelInfo,
  RetrievedChunk,
  SearchMode,
} from '../types/api';
import {
  formatLatency,
  formatMonthlyCost,
  formatNumber,
  formatPercent,
  formatShortModel,
  formatUsd,
  getSearchModeLabel,
} from '../utils/format';
import { EmptyState, ErrorBanner } from '../components/EmptyState';
import { ProviderBadge, ScorePill, SearchModeBadge } from '../components/StatusBadges';

interface CopilotPageProps {
  documents: DocumentResponse[];
  models: ModelInfo[];
  onGoToDocuments: () => void;
}

interface ChatTurn {
  id: string;
  query: string;
  response: ChatQueryResponse;
  timestamp: string;
}

const SEARCH_MODES: Array<{ value: SearchMode; label: string; hint: string }> = [
  { value: 'hybrid', label: 'Híbrido (RRF)', hint: 'Vector + Léxico' },
  { value: 'vector', label: 'Vectorial', hint: 'Embeddings' },
  { value: 'lexical', label: 'Léxico', hint: 'BM25 / Texto' },
];

const QUICK_PROMPTS = [
  'Resume los puntos clave y objetivos principales del documento.',
  '¿Cuáles son las métricas, cifras o fechas más relevantes mencionadas?',
  '¿Qué riesgos, limitaciones o requisitos de cumplimiento se describen?',
];

export function CopilotPage({ documents, models, onGoToDocuments }: CopilotPageProps) {
  const [query, setQuery] = useState('');
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [topK, setTopK] = useState<number>(5);
  const [selectedModelKey, setSelectedModelKey] = useState<string>('');
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [docFilterOpen, setDocFilterOpen] = useState(false);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const activeTurn = useMemo(
    () => turns.find((t) => t.id === activeTurnId) ?? turns[turns.length - 1] ?? null,
    [turns, activeTurnId]
  );

  const maxScores = useMemo(() => {
    const chunks = activeTurn?.response.retrieved_chunks ?? [];
    return {
      vector: Math.max(0.001, ...chunks.map((c) => Math.abs(c.vector_score ?? 0))),
      lexical: Math.max(0.001, ...chunks.map((c) => Math.abs(c.lexical_score ?? 0))),
      rrf: Math.max(0.001, ...chunks.map((c) => Math.abs(c.rrf_score ?? c.score ?? 0))),
    };
  }, [activeTurn]);

  const toggleDocFilter = (id: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]
    );
  };

  const handleSubmit = async (customQuery?: string) => {
    const trimmed = (customQuery ?? query).trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setError(null);
    setHighlightedChunkId(null);

    let modelId: string | undefined;
    let provider: string | undefined;
    if (selectedModelKey) {
      const [prov, ...rest] = selectedModelKey.split('::');
      provider = prov;
      modelId = rest.join('::');
    }

    try {
      const response = await api.queryChat({
        question: trimmed,
        search_mode: searchMode,
        top_k: topK,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        model_id: modelId,
        provider,
      });

      const turn: ChatTurn = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        query: trimmed,
        response,
        timestamp: new Date().toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit' }),
      };

      setTurns((prev) => [...prev, turn]);
      setActiveTurnId(turn.id);
      if (!customQuery) setQuery('');
      setTimeout(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
      }, 60);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : 'Ocurrió un error inesperado al consultar el Copiloto RAG.'
      );
    } finally {
      setLoading(false);
    }
  };

  const handleCitationClick = (turnId: string, citation: Citation) => {
    setActiveTurnId(turnId);
    setHighlightedChunkId(citation.chunk_id);
  };

  const handleClearChat = () => {
    setTurns([]);
    setActiveTurnId(null);
    setHighlightedChunkId(null);
    setError(null);
  };

  return (
    <div className="space-y-4 animate-fade-in">
      {/* Control bar */}
      <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Search mode selector */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="inline-flex rounded-lg bg-slate-100 p-1">
              {SEARCH_MODES.map((m) => {
                const active = searchMode === m.value;
                return (
                  <button
                    key={m.value}
                    type="button"
                    onClick={() => setSearchMode(m.value)}
                    className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? 'bg-white text-brand-700 shadow-sm ring-1 ring-slate-200/80'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                    title={m.hint}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>

            {/* top_k */}
            <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
              <span>Top-K</span>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
              >
                {[3, 5, 8, 10, 12].map((k) => (
                  <option key={k} value={k}>
                    {k} chunks
                  </option>
                ))}
              </select>
            </label>

            {/* Model selector */}
            <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
              <Cpu className="h-3.5 w-3.5 text-slate-400" />
              <select
                value={selectedModelKey}
                onChange={(e) => setSelectedModelKey(e.target.value)}
                className="max-w-[240px] rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
              >
                <option value="">Modelo por defecto del servidor</option>
                {models
                  .filter((m) => m.available)
                  .map((m) => (
                    <option
                      key={`${m.provider}::${m.model_id}`}
                      value={`${m.provider}::${m.model_id}`}
                    >
                      {formatShortModel(m.model_id)}
                    </option>
                  ))}
              </select>
            </label>

            {/* Document filter */}
            <div className="relative">
              <button
                type="button"
                onClick={() => setDocFilterOpen((o) => !o)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                  selectedDocIds.length > 0
                    ? 'border-brand-200 bg-brand-50 text-brand-700'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Filter className="h-3.5 w-3.5" />
                {selectedDocIds.length === 0
                  ? `Todos los PDFs (${documents.length})`
                  : `${selectedDocIds.length} doc${selectedDocIds.length > 1 ? 's' : ''} seleccionado${selectedDocIds.length > 1 ? 's' : ''}`}
              </button>

              {docFilterOpen && (
                <div className="absolute left-0 top-full z-20 mt-2 w-72 rounded-xl border border-slate-200 bg-white p-2 shadow-panel">
                  <div className="mb-1.5 flex items-center justify-between px-2 py-1">
                    <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Filtrar documentos
                    </span>
                    <button
                      type="button"
                      onClick={() => setDocFilterOpen(false)}
                      className="text-slate-400 hover:text-slate-600"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {documents.length === 0 ? (
                    <div className="px-2 py-4 text-center text-xs text-slate-500">
                      Aún no hay documentos indexados.
                    </div>
                  ) : (
                    <div className="max-h-56 space-y-0.5 overflow-y-auto">
                      {documents.map((doc) => {
                        const checked = selectedDocIds.includes(doc.id);
                        return (
                          <label
                            key={doc.id}
                            className="flex cursor-pointer items-center gap-2.5 rounded-lg px-2 py-1.5 text-xs hover:bg-slate-50"
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleDocFilter(doc.id)}
                              className="h-3.5 w-3.5 rounded border-slate-300 text-brand-600 focus:ring-brand-500"
                            />
                            <span className="truncate font-medium text-slate-700" title={doc.filename}>
                              {doc.filename}
                            </span>
                            <span className="ml-auto shrink-0 text-[10px] text-slate-400">
                              {doc.page_count}p
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  )}
                  {selectedDocIds.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setSelectedDocIds([])}
                      className="mt-2 w-full rounded-lg border border-slate-200 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                    >
                      Limpiar filtro
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>

          {turns.length > 0 && (
            <button
              type="button"
              onClick={handleClearChat}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-rose-600"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Limpiar conversación
            </button>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {documents.length === 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
            <span>
              No hay documentos PDF indexados todavía. Sube un PDF o carga el documento demo para obtener respuestas con citas verificadas.
            </span>
          </div>
          <button
            type="button"
            onClick={onGoToDocuments}
            className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-amber-700"
          >
            Ir a Documentos
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main split workspace */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Chat column */}
        <div className="flex min-h-[600px] flex-col rounded-xl border border-slate-200/80 bg-white shadow-card lg:col-span-7 xl:col-span-8">
          {/* Message feed */}
          <div className="flex-1 space-y-5 overflow-y-auto p-5" style={{ maxHeight: 'calc(100vh - 300px)' }}>
            {turns.length === 0 && !loading ? (
              <div className="flex h-full flex-col items-center justify-center py-8">
                <EmptyState
                  icon={<MessageSquareText className="h-6 w-6 text-brand-600" />}
                  title="Haz una pregunta a tu base documental"
                  description="Cada respuesta incluye citas verificadas por página, comprobación anti-alucinación, trazas RRF y coste estimado en USD."
                  className="w-full max-w-xl border-slate-200"
                  action={
                    <div className="flex flex-wrap justify-center gap-2">
                      {QUICK_PROMPTS.map((prompt) => (
                        <button
                          key={prompt}
                          type="button"
                          onClick={() => {
                            setQuery(prompt);
                            inputRef.current?.focus();
                          }}
                          className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-brand-300 hover:bg-brand-50 hover:text-brand-700"
                        >
                          {prompt}
                        </button>
                      ))}
                    </div>
                  }
                />
              </div>
            ) : (
              <>
                {turns.map((turn) => {
                  const isSelected = activeTurn?.id === turn.id;
                  const res = turn.response;
                  const check = res.citation_check;

                  return (
                    <div key={turn.id} className="space-y-3 animate-fade-in">
                      {/* User message */}
                      <div className="flex justify-end">
                        <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-brand-600 px-4 py-2.5 text-sm text-white shadow-sm">
                          <p className="leading-relaxed">{turn.query}</p>
                          <div className="mt-1 text-right text-[10px] text-brand-200">
                            {turn.timestamp}
                          </div>
                        </div>
                      </div>

                      {/* Assistant card */}
                      <div
                        onClick={() => setActiveTurnId(turn.id)}
                        className={`cursor-pointer rounded-2xl rounded-tl-sm border p-4 transition ${
                          isSelected
                            ? 'border-brand-300 bg-white ring-2 ring-brand-500/10'
                            : 'border-slate-200 bg-slate-50/40 hover:border-slate-300'
                        }`}
                      >
                        {/* Header metadata */}
                        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <div className="flex h-6 w-6 items-center justify-center rounded-lg bg-brand-100 text-brand-700">
                              <Sparkles className="h-3.5 w-3.5" />
                            </div>
                            <span className="text-xs font-semibold text-slate-900">
                              {formatShortModel(res.model_id)}
                            </span>
                            <ProviderBadge provider={res.provider} />
                            <SearchModeBadge mode={res.search_mode} />
                          </div>

                          <div className="flex items-center gap-1.5">
                            {res.abstained ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                                <AlertTriangle className="h-3 w-3" />
                                Abstención segura
                              </span>
                            ) : check.has_citations && check.invalid_citations === 0 ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                                <ShieldCheck className="h-3 w-3" />
                                {check.valid_citations}/{check.total_citations} citas válidas
                              </span>
                            ) : check.total_citations > 0 ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                                <AlertTriangle className="h-3 w-3" />
                                {check.valid_citations}/{check.total_citations} citas válidas
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-inset ring-slate-500/20">
                                Sin citas inline
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Answer text */}
                        <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                          {res.answer}
                        </div>

                        {/* Citations */}
                        {res.citations.length > 0 && (
                          <div className="mt-4 border-t border-slate-200/70 pt-3">
                            <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                              <BookOpen className="h-3.5 w-3.5 text-brand-500" />
                              Citas verificadas ({res.citations.length})
                            </div>
                            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                              {res.citations.map((citation, idx) => (
                                <button
                                  key={`${citation.chunk_id}-${idx}`}
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handleCitationClick(turn.id, citation);
                                  }}
                                  className={`group rounded-lg border p-2.5 text-left transition ${
                                    isSelected && highlightedChunkId === citation.chunk_id
                                      ? 'border-brand-400 bg-brand-50/70 ring-1 ring-brand-400'
                                      : 'border-slate-200 bg-white hover:border-brand-300 hover:bg-brand-50/30'
                                  }`}
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-brand-700">
                                      <span className="rounded bg-brand-100 px-1.5 py-0.5 text-[10px]">
                                        [{citation.index}]
                                      </span>
                                      <span className="truncate text-slate-800">
                                        {citation.filename}
                                      </span>
                                    </span>
                                    <span className="shrink-0 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 tabular-nums">
                                      pág. {citation.page_number}
                                    </span>
                                  </div>
                                  {citation.excerpt && (
                                    <p className="mt-1.5 line-clamp-2 text-[11px] leading-snug text-slate-500">
                                      “{citation.excerpt}”
                                    </p>
                                  )}
                                </button>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Metrics strip */}
                        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1.5 border-t border-slate-200/70 pt-2.5 text-[11px] text-slate-500 tabular-nums">
                          <span className="inline-flex items-center gap-1">
                            <Timer className="h-3.5 w-3.5 text-slate-400" />
                            Total: <strong className="text-slate-700">{formatLatency(res.latency_ms)}</strong>
                          </span>
                          <span>
                            Retrieval: <strong className="text-slate-700">{formatLatency(res.retrieval_latency_ms)}</strong>
                          </span>
                          <span>
                            Tokens: <strong className="text-slate-700">{formatNumber(res.tokens_in)} in</strong> /{' '}
                            <strong className="text-slate-700">{formatNumber(res.tokens_out)} out</strong>
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <Coins className="h-3.5 w-3.5 text-amber-500" />
                            Coste: <strong className="text-slate-700">{formatUsd(res.cost_usd)}</strong>
                          </span>
                          <span>
                            10k/mes: <strong className="text-amber-700">{formatMonthlyCost(res.projected_monthly_cost_10k_usd)}</strong>
                          </span>
                          <span className="ml-auto inline-flex items-center gap-1">
                            Precisión citas:
                            <ScorePill value={check.citation_precision} decimals={0} />
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })}

                {loading && (
                  <div className="flex items-center gap-3 rounded-2xl border border-brand-200 bg-brand-50/40 px-4 py-3 text-sm text-brand-700">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>
                      Recuperando chunks ({getSearchModeLabel(searchMode)}) y verificando citas…
                    </span>
                  </div>
                )}
                <div ref={messagesEndRef} />
              </>
            )}
          </div>

          {/* Input composer */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSubmit();
            }}
            className="border-t border-slate-200/80 bg-slate-50/50 p-3.5"
          >
            <div className="flex items-end gap-2.5">
              <textarea
                ref={inputRef}
                rows={2}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                placeholder="Escribe tu pregunta sobre los documentos indexados… (Enter para enviar, Shift+Enter nueva línea)"
                className="flex-1 resize-none rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
              />
              <button
                type="submit"
                disabled={loading || !query.trim()}
                className="inline-flex h-[46px] shrink-0 items-center gap-2 rounded-xl bg-brand-600 px-4 text-sm font-medium text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Send className="h-4 w-4" />
                )}
                <span className="hidden sm:inline">Enviar</span>
              </button>
            </div>
          </form>
        </div>

        {/* RRF Chunks Side Panel */}
        <div className="flex min-h-[600px] flex-col rounded-xl border border-slate-200/80 bg-white shadow-card lg:col-span-5 xl:col-span-4">
          <div className="flex items-center justify-between border-b border-slate-200/80 px-4 py-3.5">
            <div className="flex items-center gap-2">
              <FileSearch className="h-4 w-4 text-brand-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                {activeTurn?.response.search_mode === 'hybrid' || !activeTurn
                  ? 'Evidencia y Ranking RRF'
                  : 'Evidencia y Ranking'}
              </h2>
            </div>
            {activeTurn && (
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-600 tabular-nums">
                {activeTurn.response.retrieved_chunks.length} chunks
              </span>
            )}
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto p-4" style={{ maxHeight: 'calc(100vh - 245px)' }}>
            {!activeTurn ? (
              <div className="flex h-full flex-col items-center justify-center py-12 text-center">
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-slate-100 text-slate-400">
                  <FileSearch className="h-5 w-5" />
                </div>
                <p className="text-sm font-medium text-slate-700">Sin chunks recuperados aún</p>
                <p className="mt-1 max-w-xs text-xs text-slate-500">
                  Envía una consulta para inspeccionar el scoring vectorial, léxico (BM25) y la fusión RRF de cada fragmento.
                </p>
              </div>
            ) : (
              <>
                {/* Citation health summary */}
                <div className="rounded-xl bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/70">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-600">Precisión de citas</span>
                    <span className="font-bold text-slate-900 tabular-nums">
                      {formatPercent(activeTurn.response.citation_check.citation_precision)}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-3 text-[11px] text-slate-500 tabular-nums">
                    <span className="inline-flex items-center gap-1 text-emerald-700">
                      <CheckCircle2 className="h-3 w-3" />
                      {activeTurn.response.citation_check.valid_citations} válidas
                    </span>
                    <span className="inline-flex items-center gap-1 text-rose-600">
                      <AlertTriangle className="h-3 w-3" />
                      {activeTurn.response.citation_check.invalid_citations} inválidas
                    </span>
                    <span className="ml-auto text-slate-500">
                      Modo: <strong className="text-slate-700">{activeTurn.response.search_mode}</strong>
                    </span>
                  </div>
                </div>

                {activeTurn.response.retrieved_chunks.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-500">
                    No se recuperaron fragmentos para esta consulta.
                  </p>
                ) : (
                  activeTurn.response.retrieved_chunks.map((chunk: RetrievedChunk) => {
                    const isHighlighted = highlightedChunkId === chunk.chunk_id;
                    const vecScore = chunk.vector_score ?? 0;
                    const lexScore = chunk.lexical_score ?? 0;
                    const rrfScore = chunk.rrf_score ?? chunk.score ?? 0;
                    const vecWidth = Math.min(100, (Math.max(0, vecScore) / maxScores.vector) * 100);
                    const lexWidth = Math.min(100, (Math.max(0, lexScore) / maxScores.lexical) * 100);
                    const rrfWidth = Math.min(100, (Math.max(0, rrfScore) / maxScores.rrf) * 100);

                    return (
                      <div
                        key={chunk.chunk_id}
                        onClick={() => setHighlightedChunkId(chunk.chunk_id)}
                        className={`cursor-pointer rounded-xl border p-3.5 transition ${
                          isHighlighted
                            ? 'border-brand-400 bg-brand-50/40 ring-2 ring-brand-500/15'
                            : 'border-slate-200 bg-white hover:border-slate-300'
                        }`}
                      >
                        <div className="mb-2 flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-slate-900 text-[10px] font-bold text-white tabular-nums">
                              [{chunk.citation_index}]
                            </span>
                            <span className="truncate text-xs font-semibold text-slate-800" title={chunk.filename}>
                              {chunk.filename}
                            </span>
                          </div>
                          <span className="shrink-0 rounded-md bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 tabular-nums">
                            pág. {chunk.page_number} · c{chunk.chunk_index}
                          </span>
                        </div>

                        {/* Score bars */}
                        <div className="mb-2.5 space-y-1.5 rounded-lg bg-slate-50/80 p-2">
                          <ScoreBar
                            label={activeTurn.response.search_mode === 'hybrid' ? 'RRF' : 'Score final'}
                            value={activeTurn.response.search_mode === 'hybrid' ? rrfScore : chunk.score}
                            widthPct={
                              activeTurn.response.search_mode === 'hybrid'
                                ? rrfWidth
                                : Math.min(
                                    100,
                                    (Math.max(0, chunk.score) /
                                      Math.max(
                                        0.001,
                                        ...activeTurn.response.retrieved_chunks.map((c) => Math.abs(c.score))
                                      )) *
                                      100
                                  )
                            }
                            barClass="bg-brand-600"
                          />
                          {chunk.vector_score !== null && (
                            <ScoreBar
                              label="Vector"
                              value={vecScore}
                              widthPct={vecWidth}
                              barClass="bg-sky-500"
                            />
                          )}
                          {chunk.lexical_score !== null && (
                            <ScoreBar
                              label="Léxico"
                              value={lexScore}
                              widthPct={lexWidth}
                              barClass="bg-emerald-500"
                            />
                          )}
                        </div>

                        <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
                          {chunk.content}
                        </p>
                      </div>
                    );
                  })
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function ScoreBar({
  label,
  value,
  widthPct,
  barClass,
}: {
  label: string;
  value: number;
  widthPct: number;
  barClass: string;
}) {
  return (
    <div className="flex items-center gap-2 text-[10px]">
      <span className="w-16 shrink-0 font-medium text-slate-500">{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-200/80">
        <div
          className={`h-full rounded-full transition-all duration-300 ${barClass}`}
          style={{ width: `${Math.max(2, widthPct)}%` }}
        />
      </div>
      <span className="w-12 shrink-0 text-right font-mono font-medium text-slate-700 tabular-nums">
        {Number.isFinite(value) ? value.toFixed(4) : '0.0000'}
      </span>
    </div>
  );
}

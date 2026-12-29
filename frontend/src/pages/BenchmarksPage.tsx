import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Clock,
  Cpu,
  FlaskConical,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  ShieldQuestion,
  Trash2,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type {
  BenchmarkRunDetail,
  BenchmarkRunSummary,
  DocumentResponse,
  GoldenItem,
  ModelInfo,
  SearchMode,
} from '../types/api';
import { formatDateTime, formatLatency, formatNumber, formatUsd } from '../utils/format';
import { EmptyState, ErrorBanner } from '../components/EmptyState';
import { ProviderBadge, RunStatusBadge, SearchModeBadge } from '../components/StatusBadges';

interface BenchmarksPageProps {
  documents: DocumentResponse[];
  models: ModelInfo[];
  modelsLoading: boolean;
  runs: BenchmarkRunSummary[];
  runsLoading: boolean;
  onRefreshRuns: () => Promise<void>;
  onBenchmarkCompleted: (run: BenchmarkRunDetail) => void;
  onOpenRunResults: (runId: string) => void;
}

function modelKey(m: { model_id: string; provider: string }): string {
  return `${m.provider}::${m.model_id}`;
}

export function BenchmarksPage({
  documents,
  models,
  modelsLoading,
  runs,
  runsLoading,
  onRefreshRuns,
  onBenchmarkCompleted,
  onOpenRunResults,
}: BenchmarksPageProps) {
  const [runName, setRunName] = useState<string>(() => {
    const now = new Date();
    const label = now.toLocaleDateString('es-ES', { day: '2-digit', month: 'short' });
    const time = now.toLocaleTimeString('es-ES', { hour: '2-digit', minute: '2-digit' });
    return `Eval RAG Híbrido — ${label} ${time}`;
  });
  const [searchMode, setSearchMode] = useState<SearchMode>('hybrid');
  const [topK, setTopK] = useState<number>(5);
  const [selectedModelKeys, setSelectedModelKeys] = useState<string[]>([]);
  const [judgeModelKey, setJudgeModelKey] = useState<string>('');
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const initializedModelsRef = useRef(false);

  // Golden dataset
  const [activePreset, setActivePreset] = useState<'atlaspay' | 'convenio' | 'combined'>('atlaspay');
  const [datasetMeta, setDatasetMeta] = useState<{ name: string; description: string }>({
    name: '',
    description: '',
  });
  const [datasetItems, setDatasetItems] = useState<GoldenItem[]>([]);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [datasetModified, setDatasetModified] = useState(false);

  // New question form
  const [showAddQuestion, setShowAddQuestion] = useState(false);
  const [newQuestion, setNewQuestion] = useState('');
  const [newExpected, setNewExpected] = useState('');
  const [newCategory, setNewCategory] = useState('factual');
  const [newPages, setNewPages] = useState('');
  const [newUnanswerable, setNewUnanswerable] = useState(false);

  // Execution state
  const [running, setRunning] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [runError, setRunError] = useState<string | null>(null);
  const [deletingRunId, setDeletingRunId] = useState<string | null>(null);

  // Pre-select ONLY real active models (and a real Judge) when available; fall back to Mock.
  useEffect(() => {
    if (initializedModelsRef.current || models.length === 0) return;
    initializedModelsRef.current = true;
    const avail = models.filter((m) => m.available);
    const realAvail = avail.filter((m) => m.provider !== 'mock');
    if (realAvail.length > 0) {
      setSelectedModelKeys(realAvail.map(modelKey));
      const preferredJudge =
        realAvail.find((m) => m.model_id === '@cf/meta/llama-3.3-70b-instruct-fp8-fast') ??
        realAvail.find((m) => m.model_id === 'qwen/qwen3.8-27b') ??
        realAvail[0];
      setJudgeModelKey(modelKey(preferredJudge));
    } else {
      const defaults = (avail.length > 0 ? avail : models).slice(0, 3);
      setSelectedModelKeys(defaults.map(modelKey));
      if (avail.length > 0) {
        setJudgeModelKey(modelKey(avail[0]));
      }
    }
  }, [models]);

  const loadSampleDataset = async (preset: 'atlaspay' | 'convenio' | 'combined' = activePreset) => {
    setDatasetLoading(true);
    setDatasetError(null);
    setActivePreset(preset);
    try {
      const res = await api.getSampleDataset(preset);
      setDatasetMeta({ name: res.name, description: res.description });
      setDatasetItems(res.items);
      setDatasetModified(false);
    } catch (err) {
      setDatasetError(
        err instanceof ApiError
          ? err.detail
          : 'No se pudo cargar el golden dataset de ejemplo.'
      );
    } finally {
      setDatasetLoading(false);
    }
  };

  useEffect(() => {
    void loadSampleDataset('atlaspay');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Elapsed timer during benchmark execution
  useEffect(() => {
    if (!running) {
      setElapsedSec(0);
      return;
    }
    const timer = window.setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running]);

  const toggleModel = (m: ModelInfo) => {
    if (!m.available) return;
    const key = modelKey(m);
    setSelectedModelKeys((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key]
    );
  };

  const toggleDoc = (id: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id]
    );
  };

  const handleUpdateQuestion = (questionId: string, patch: Partial<GoldenItem>) => {
    setDatasetItems((prev) =>
      prev.map((item) => (item.question_id === questionId ? { ...item, ...patch } : item))
    );
    setDatasetModified(true);
  };

  const handleRemoveQuestion = (questionId: string) => {
    setDatasetItems((prev) => prev.filter((item) => item.question_id !== questionId));
    setDatasetModified(true);
  };

  const handleAddQuestion = () => {
    if (!newQuestion.trim()) return;
    const pages = newPages
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    const item: GoldenItem = {
      question_id: `q-custom-${Date.now()}`,
      question: newQuestion.trim(),
      expected_answer: newExpected.trim(),
      expected_pages: pages,
      is_unanswerable: newUnanswerable,
      category: newUnanswerable ? 'abstencion' : newCategory.trim() || 'general',
    };
    setDatasetItems((prev) => [...prev, item]);
    setDatasetModified(true);
    setNewQuestion('');
    setNewExpected('');
    setNewCategory('factual');
    setNewPages('');
    setNewUnanswerable(false);
    setShowAddQuestion(false);
  };

  const availableModels = useMemo(() => models.filter((m) => m.available), [models]);
  const realModels = useMemo(
    () => availableModels.filter((m) => m.provider !== 'mock'),
    [availableModels]
  );
  const mockModels = useMemo(
    () => availableModels.filter((m) => m.provider === 'mock'),
    [availableModels]
  );

  const selectedModelsList = useMemo(() => {
    return availableModels.filter((m) => selectedModelKeys.includes(modelKey(m)));
  }, [availableModels, selectedModelKeys]);

  const totalEvaluations = selectedModelsList.length * datasetItems.length;

  const handleRunBenchmark = async () => {
    if (selectedModelsList.length === 0) {
      setRunError('Selecciona al menos un modelo para evaluar.');
      return;
    }
    if (datasetItems.length === 0) {
      setRunError('El golden dataset debe contener al menos una pregunta.');
      return;
    }

    setRunning(true);
    setRunError(null);

    let judgeModelId: string | undefined;
    let judgeProvider: string | undefined;
    if (judgeModelKey) {
      const [prov, ...rest] = judgeModelKey.split('::');
      judgeProvider = prov;
      judgeModelId = rest.join('::');
    }

    try {
      const result = await api.runBenchmark({
        name: runName.trim() || `Benchmark ${new Date().toISOString().slice(0, 16)}`,
        models: selectedModelsList.map((m) => ({ model_id: m.model_id, provider: m.provider })),
        search_mode: searchMode,
        top_k: topK,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        dataset_name: datasetModified ? `${datasetMeta.name || activePreset}-edited` : activePreset,
        questions: datasetModified ? datasetItems : undefined,
        judge_model: judgeModelId,
        judge_provider: judgeProvider,
      });

      await onRefreshRuns();
      onBenchmarkCompleted(result);
    } catch (err) {
      setRunError(
        err instanceof ApiError
          ? err.detail
          : 'Error al ejecutar el benchmark. Revisa los logs del backend.'
      );
    } finally {
      setRunning(false);
    }
  };

  const handleDeleteRun = async (id: string) => {
    setDeletingRunId(id);
    setRunError(null);
    try {
      await api.deleteBenchmark(id);
      await onRefreshRuns();
    } catch (err) {
      setRunError(
        err instanceof ApiError ? err.detail : 'No se pudo eliminar el benchmark.'
      );
    } finally {
      setDeletingRunId(null);
    }
  };

  return (
    <div className="space-y-5 animate-fade-in">
      {runError && <ErrorBanner message={runError} onDismiss={() => setRunError(null)} />}

      {/* Running progress banner */}
      {running && (
        <div className="rounded-xl border border-brand-200 bg-brand-50 p-4 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-brand-600 text-white">
                <Loader2 className="h-5 w-5 animate-spin" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-brand-900">
                  Ejecutando benchmark multi-modelo…
                </h3>
                <p className="text-xs text-brand-700">
                  Evaluando {selectedModelsList.length} modelo{selectedModelsList.length !== 1 ? 's' : ''} ×{' '}
                  {datasetItems.length} preguntas = <strong>{totalEvaluations} evaluaciones</strong> (RAG + citas + juez LLM).
                </p>
              </div>
            </div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-white px-3 py-1 text-xs font-semibold text-brand-700 ring-1 ring-brand-200 tabular-nums">
              <Clock className="h-3.5 w-3.5" />
              {elapsedSec} s
            </div>
          </div>
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-brand-100">
            <div className="h-full w-2/5 animate-pulse rounded-full bg-brand-600" />
          </div>
        </div>
      )}

      {/* Configuration card */}
      <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Configuración de la evaluación</h2>
            <p className="text-xs text-slate-500">
              Define los parámetros de recuperación RAG, el modelo juez y el alcance documental.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void handleRunBenchmark()}
            disabled={running || selectedModelsList.length === 0 || datasetItems.length === 0}
            className="inline-flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {running ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4 fill-current" />
            )}
            Ejecutar Benchmark ({totalEvaluations})
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div className="lg:col-span-2">
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Nombre del benchmark
            </label>
            <input
              type="text"
              value={runName}
              onChange={(e) => setRunName(e.target.value)}
              placeholder="Ej. Comparativa GPT vs Llama Q4"
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Modo de búsqueda
            </label>
            <select
              value={searchMode}
              onChange={(e) => setSearchMode(e.target.value as SearchMode)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
            >
              <option value="hybrid">RAG Híbrido (RRF)</option>
              <option value="vector">Vectorial (Embeddings)</option>
              <option value="lexical">Léxico (BM25)</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Chunks recuperados (Top-K)
            </label>
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
            >
              {[3, 5, 8, 10].map((k) => (
                <option key={k} value={k}>
                  Top-{k} chunks
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Modelo Juez (LLM-as-a-Judge)
            </label>
            <select
              value={judgeModelKey}
              onChange={(e) => setJudgeModelKey(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
            >
              <option value="">Automático (según configuración del backend)</option>
              {availableModels.map((m) => (
                <option key={modelKey(m)} value={modelKey(m)}>
                  {m.display_name} — {m.provider}
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              Documentos objetivo ({selectedDocIds.length === 0 ? 'Todos' : selectedDocIds.length})
            </label>
            {documents.length === 0 ? (
              <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span>Sin documentos indexados aún. Sube un PDF o carga la demo antes de ejecutar.</span>
              </div>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {documents.map((doc) => {
                  const active = selectedDocIds.includes(doc.id);
                  return (
                    <button
                      key={doc.id}
                      type="button"
                      onClick={() => toggleDoc(doc.id)}
                      className={`inline-flex max-w-[200px] items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'border-brand-300 bg-brand-50 text-brand-700'
                          : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100'
                      }`}
                      title={doc.filename}
                    >
                      {active && <Check className="h-3 w-3 shrink-0" />}
                      <span className="truncate">{doc.filename}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Multi-model selection */}
      <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-brand-600" />
            <h2 className="text-sm font-semibold text-slate-900">
              Modelos a comparar ({selectedModelKeys.length} seleccionados)
            </h2>
          </div>
          {models.length > 0 && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() =>
                  setSelectedModelKeys(
                    models.filter((m) => m.available).map(modelKey)
                  )
                }
                className="text-xs font-medium text-brand-600 hover:text-brand-800"
              >
                Seleccionar disponibles
              </button>
              <span className="text-slate-300">·</span>
              <button
                type="button"
                onClick={() => setSelectedModelKeys([])}
                className="text-xs font-medium text-slate-500 hover:text-slate-700"
              >
                Limpiar
              </button>
            </div>
          )}
        </div>

        {modelsLoading ? (
          <div className="flex items-center justify-center gap-2 py-10 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-brand-600" />
            Cargando catálogo de modelos…
          </div>
        ) : models.length === 0 ? (
          <EmptyState
            icon={<Cpu className="h-5 w-5 text-slate-400" />}
            title="No hay modelos disponibles"
            description="No se pudieron cargar modelos desde /api/v1/benchmarks/models."
            className="border-0 py-8"
          />
        ) : (
          <div className="space-y-4">
            {realModels.length > 0 && (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                {realModels.map((m) => {
                  const key = modelKey(m);
                  const selected = selectedModelKeys.includes(key);
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => toggleModel(m)}
                      title={m.description}
                      className={`flex flex-col justify-between rounded-xl border p-4 text-left transition ${
                        selected
                          ? 'border-brand-500 bg-brand-50/40 ring-2 ring-brand-500/15'
                          : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/50'
                      }`}
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="truncate text-sm font-semibold text-slate-900">
                                {m.display_name}
                              </span>
                              <ProviderBadge provider={m.provider} isLocal={m.is_local} />
                            </div>
                          </div>
                          <div
                            className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-md border transition ${
                              selected
                                ? 'border-brand-600 bg-brand-600 text-white'
                                : 'border-slate-300 bg-white'
                            }`}
                          >
                            {selected && <Check className="h-3.5 w-3.5" />}
                          </div>
                        </div>
                        {m.description && (
                          <p className="mt-2 line-clamp-2 text-xs text-slate-600">{m.description}</p>
                        )}
                      </div>
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70 pt-2.5 text-[11px] tabular-nums">
                        <div className="flex items-center gap-3 text-slate-600">
                          <span>
                            In: <strong className="text-slate-900">{formatUsd(m.input_price_per_1m, 2)}</strong>/1M
                          </span>
                          <span>
                            Out: <strong className="text-slate-900">{formatUsd(m.output_price_per_1m, 2)}</strong>/1M
                          </span>
                        </div>
                        <span className="inline-flex items-center gap-1 font-medium text-emerald-700">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                          Disponible
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}

            {mockModels.length > 0 && (
              <div className="border-t border-slate-200/70 pt-3">
                <div className="mb-2.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Simulación / Baseline Mock
                </div>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {mockModels.map((m) => {
                    const key = modelKey(m);
                    const selected = selectedModelKeys.includes(key);
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => toggleModel(m)}
                        title={m.description}
                        className={`flex flex-col justify-between rounded-xl border p-3.5 text-left transition ${
                          selected
                            ? 'border-brand-500 bg-brand-50/40 ring-2 ring-brand-500/15'
                            : 'border-slate-200 bg-slate-50/50 hover:border-slate-300'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="truncate text-xs font-semibold text-slate-800">
                              {m.display_name}
                            </span>
                            <ProviderBadge provider={m.provider} isLocal={m.is_local} />
                          </div>
                          <div
                            className={`flex h-4 w-4 shrink-0 items-center justify-center rounded border transition ${
                              selected
                                ? 'border-brand-600 bg-brand-600 text-white'
                                : 'border-slate-300 bg-white'
                            }`}
                          >
                            {selected && <Check className="h-3 w-3" />}
                          </div>
                        </div>
                        <div className="mt-2 flex items-center gap-3 text-[11px] text-slate-500 tabular-nums">
                          <span>In: {formatUsd(m.input_price_per_1m, 2)}/1M</span>
                          <span>Out: {formatUsd(m.output_price_per_1m, 2)}/1M</span>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Golden Dataset Editor */}
      <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <FlaskConical className="h-4 w-4 text-brand-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Golden Dataset ({datasetItems.length} preguntas)
              </h2>
              {datasetModified && (
                <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                  Personalizado
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              {datasetMeta.description ||
                'Edita preguntas, añade casos de abstención o selecciona un preset.'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={activePreset}
              onChange={(e) =>
                void loadSampleDataset(e.target.value as 'atlaspay' | 'convenio' | 'combined')
              }
              disabled={datasetLoading}
              aria-label="Preset de dataset"
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 shadow-sm focus:border-brand-500 focus:outline-none"
            >
              <option value="atlaspay">AtlasPay Arquitectura v3.2 (6 preguntas)</option>
              <option value="convenio">Convenio TIC &amp; Políticas RRHH 2026 (8 preguntas)</option>
              <option value="combined">Suite Multi-Documento Combinada (14 preguntas)</option>
            </select>
            <button
              type="button"
              onClick={() => void loadSampleDataset(activePreset)}
              disabled={datasetLoading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Restaurar preset
            </button>
            <button
              type="button"
              onClick={() => setShowAddQuestion((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
            >
              <Plus className="h-3.5 w-3.5" />
              Añadir pregunta
            </button>
          </div>
        </div>

        {datasetError && (
          <ErrorBanner
            message={datasetError}
            onRetry={() => void loadSampleDataset()}
            className="mb-4"
          />
        )}

        {/* Add question form */}
        {showAddQuestion && (
          <div className="mb-4 rounded-xl border border-brand-200 bg-brand-50/40 p-4 space-y-3">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="md:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-700">Pregunta</label>
                <input
                  type="text"
                  value={newQuestion}
                  onChange={(e) => setNewQuestion(e.target.value)}
                  placeholder="Ej. ¿Cuál es el SLA garantizado en el plan Enterprise?"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
                />
              </div>
              <div className="md:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Respuesta esperada (referencia para el juez)
                </label>
                <textarea
                  rows={2}
                  value={newExpected}
                  onChange={(e) => setNewExpected(e.target.value)}
                  placeholder="Respuesta ideal o criterio de abstención…"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Categoría</label>
                <input
                  type="text"
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                  placeholder="factual, comparativa, cifra…"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-brand-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">
                  Páginas esperadas (separadas por coma)
                </label>
                <input
                  type="text"
                  value={newPages}
                  onChange={(e) => setNewPages(e.target.value)}
                  placeholder="1, 3"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-brand-500 focus:outline-none"
                />
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={newUnanswerable}
                  onChange={(e) => setNewUnanswerable(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-amber-600 focus:ring-amber-500"
                />
                Pregunta no respondible (evalúa abstención anti-alucinación)
              </label>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowAddQuestion(false)}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  Cancelar
                </button>
                <button
                  type="button"
                  onClick={handleAddQuestion}
                  disabled={!newQuestion.trim()}
                  className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-50"
                >
                  Guardar pregunta
                </button>
              </div>
            </div>
          </div>
        )}

        {datasetLoading ? (
          <div className="flex items-center justify-center gap-2 py-10 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-brand-600" />
            Cargando golden dataset…
          </div>
        ) : datasetItems.length === 0 ? (
          <p className="py-8 text-center text-sm text-slate-500">
            No hay preguntas en el dataset. Añade una o pulsa «Restaurar demo».
          </p>
        ) : (
          <div className="space-y-2.5">
            {datasetItems.map((item, idx) => (
              <div
                key={item.question_id}
                className="rounded-xl border border-slate-200 bg-slate-50/40 p-3.5 transition hover:border-slate-300"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="flex flex-1 flex-col gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="flex h-5 w-5 items-center justify-center rounded-md bg-slate-900 text-[10px] font-bold text-white tabular-nums">
                        {idx + 1}
                      </span>
                      <span className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-inset ring-slate-200">
                        {item.category}
                      </span>
                      {item.is_unanswerable && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                          <ShieldQuestion className="h-3 w-3" />
                          No respondible
                        </span>
                      )}
                      {item.expected_pages.length > 0 && (
                        <span className="text-[11px] text-slate-500 tabular-nums">
                          Págs: {item.expected_pages.join(', ')}
                        </span>
                      )}
                    </div>
                    <input
                      type="text"
                      value={item.question}
                      onChange={(e) => handleUpdateQuestion(item.question_id, { question: e.target.value })}
                      className="w-full rounded-lg border border-transparent bg-transparent px-1.5 py-1 text-sm font-medium text-slate-900 focus:border-brand-300 focus:bg-white focus:outline-none"
                    />
                    <input
                      type="text"
                      value={item.expected_answer}
                      onChange={(e) =>
                        handleUpdateQuestion(item.question_id, { expected_answer: e.target.value })
                      }
                      placeholder="Respuesta esperada…"
                      className="w-full rounded-lg border border-transparent bg-transparent px-1.5 py-0.5 text-xs text-slate-600 focus:border-brand-300 focus:bg-white focus:outline-none"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={() => handleRemoveQuestion(item.question_id)}
                    className="rounded-lg p-1.5 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                    title="Eliminar pregunta"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Recent Runs History */}
      <div className="overflow-hidden rounded-xl border border-slate-200/80 bg-white shadow-card">
        <div className="flex items-center justify-between border-b border-slate-200/80 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">
            Historial de ejecuciones ({runs.length})
          </h2>
          {runsLoading && (
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Actualizando…
            </span>
          )}
        </div>

        {runs.length === 0 && !runsLoading ? (
          <div className="p-6">
            <EmptyState
              icon={<CheckCircle2 className="h-5 w-5 text-slate-400" />}
              title="Aún no se ha ejecutado ningún benchmark"
              description="Selecciona modelos arriba y pulsa «Ejecutar Benchmark» para generar tu primer informe comparativo."
              className="border-0 py-8"
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200/80 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-5 py-3">Nombre</th>
                  <th className="px-4 py-3">Estado</th>
                  <th className="px-4 py-3">Modo</th>
                  <th className="px-4 py-3 text-right">Modelos</th>
                  <th className="px-4 py-3 text-right">Preguntas</th>
                  <th className="px-4 py-3 text-right">Duración</th>
                  <th className="px-4 py-3">Fecha</th>
                  <th className="px-5 py-3 text-right">Acciones</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {runs.map((run) => (
                  <tr key={run.id} className="transition hover:bg-slate-50/70">
                    <td className="px-5 py-3.5">
                      <div className="font-medium text-slate-900">{run.name}</div>
                      <div className="text-[11px] text-slate-500">
                        Dataset: {run.dataset_name} · Juez: {run.judge_model || 'auto'}
                      </div>
                    </td>
                    <td className="px-4 py-3.5">
                      <RunStatusBadge status={run.status} />
                    </td>
                    <td className="px-4 py-3.5">
                      <SearchModeBadge mode={run.search_mode} />
                    </td>
                    <td className="px-4 py-3.5 text-right font-medium text-slate-700 tabular-nums">
                      {formatNumber(run.total_models)}
                    </td>
                    <td className="px-4 py-3.5 text-right font-medium text-slate-700 tabular-nums">
                      {formatNumber(run.total_questions)}
                    </td>
                    <td className="px-4 py-3.5 text-right text-slate-600 tabular-nums">
                      {formatLatency(run.duration_ms)}
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-500 whitespace-nowrap">
                      {formatDateTime(run.created_at)}
                    </td>
                    <td className="px-5 py-3.5">
                      <div className="flex items-center justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => onOpenRunResults(run.id)}
                          className="inline-flex items-center gap-1 rounded-lg bg-brand-50 px-2.5 py-1.5 text-xs font-medium text-brand-700 ring-1 ring-inset ring-brand-200 transition hover:bg-brand-100"
                        >
                          Resultados
                          <ArrowRight className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          disabled={deletingRunId === run.id}
                          onClick={() => void handleDeleteRun(run.id)}
                          className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-400 transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
                          title="Eliminar ejecución"
                        >
                          {deletingRunId === run.id ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Trash2 className="h-3.5 w-3.5" />
                          )}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

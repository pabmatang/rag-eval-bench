import { Fragment, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Coins,
  Download,
  Loader2,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trophy,
  XCircle,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { api, ApiError } from '../services/api';
import type {
  BenchmarkResultItem,
  BenchmarkRunDetail,
  BenchmarkRunSummary,
  ModelBenchmarkSummary,
} from '../types/api';
import {
  formatDateTime,
  formatLatency,
  formatMonthlyCost,
  formatNumber,
  formatPercent,
  formatShortModel,
  formatUsd,
  toPercentValue,
} from '../utils/format';
import { EmptyState, ErrorBanner } from '../components/EmptyState';
import {
  HallucinationBadge,
  ProviderBadge,
  RunStatusBadge,
  ScorePill,
  SearchModeBadge,
} from '../components/StatusBadges';

interface ResultsPageProps {
  runs: BenchmarkRunSummary[];
  selectedRunId: string | null;
  initialRunDetail: BenchmarkRunDetail | null;
  isDark?: boolean;
  onSelectRunId: (id: string) => void;
  onGoToBenchmarks: () => void;
}

type SortKey =
  | 'model_id'
  | 'avg_quality_score'
  | 'avg_faithfulness'
  | 'avg_relevance'
  | 'avg_correctness'
  | 'avg_citation_precision'
  | 'abstention_accuracy'
  | 'hallucination_rate'
  | 'avg_latency_ms'
  | 'p95_latency_ms'
  | 'projected_monthly_cost_10k_usd'
  | 'quality_per_dollar';

const SERIES_COLORS = [
  '#4F46E5', // indigo
  '#0EA5E9', // sky
  '#10B981', // emerald
  '#F59E0B', // amber
  '#E11D48', // rose
  '#8B5CF6', // violet
  '#0F766E', // teal
  '#475569', // slate
];

export function ResultsPage({
  runs,
  selectedRunId,
  initialRunDetail,
  isDark = false,
  onSelectRunId,
  onGoToBenchmarks,
}: ResultsPageProps) {
  const gridColor = isDark ? '#1e293b' : '#e2e8f0';
  const tickColor = isDark ? '#94a3b8' : '#64748b';
  const xTickColor = isDark ? '#cbd5e1' : '#475569';
  const [detail, setDetail] = useState<BenchmarkRunDetail | null>(initialRunDetail);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState<'csv' | 'json' | null>(null);

  // Sorting for comparison table
  const [sortKey, setSortKey] = useState<SortKey>('avg_quality_score');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  // Detailed inspection filters
  const [modelFilter, setModelFilter] = useState<string>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [hallucinationFilter, setHallucinationFilter] = useState<'all' | 'only' | 'grounded'>('all');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [expandedRowId, setExpandedRowId] = useState<string | null>(null);
  const [latencyScale, setLatencyScale] = useState<'linear' | 'log'>('linear');

  const effectiveRunId = selectedRunId ?? runs[0]?.id ?? null;

  useEffect(() => {
    if (!effectiveRunId) {
      setDetail(null);
      return;
    }
    if (initialRunDetail && initialRunDetail.id === effectiveRunId) {
      setDetail(initialRunDetail);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getBenchmark(effectiveRunId)
      .then((res) => {
        if (!cancelled) {
          setDetail(res);
          setExpandedRowId(null);
          setModelFilter('all');
          setCategoryFilter('all');
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.detail
              : 'No se pudo cargar el detalle del benchmark.'
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [effectiveRunId, initialRunDetail]);

  const summaries = detail?.model_summaries ?? [];
  const results = detail?.results ?? [];

  // Executive KPIs
  const kpis = useMemo(() => {
    if (summaries.length === 0) return null;
    const best = [...summaries].sort((a, b) => b.avg_quality_score - a.avg_quality_score)[0];
    const avgFaithfulness =
      summaries.reduce((acc, s) => acc + s.avg_faithfulness, 0) / summaries.length;
    const avgHallucination =
      summaries.reduce((acc, s) => acc + s.hallucination_rate, 0) / summaries.length;
    const avgMonthlyCost =
      summaries.reduce((acc, s) => acc + s.projected_monthly_cost_10k_usd, 0) / summaries.length;
    const minCost = Math.min(...summaries.map((s) => s.projected_monthly_cost_10k_usd));
    const maxCost = Math.max(...summaries.map((s) => s.projected_monthly_cost_10k_usd));
    const avgCitationPrecision =
      summaries.reduce((acc, s) => acc + s.avg_citation_precision, 0) / summaries.length;
    return {
      best,
      avgFaithfulness,
      avgHallucination,
      avgMonthlyCost,
      minCost,
      maxCost,
      avgCitationPrecision,
    };
  }, [summaries]);

  // Chart data
  const qualityBarData = useMemo(() => {
    return summaries.map((s) => ({
      name: formatShortModel(s.model_id),
      fullName: s.model_id,
      Faithfulness: Number(toPercentValue(s.avg_faithfulness).toFixed(1)),
      Relevance: Number(toPercentValue(s.avg_relevance).toFixed(1)),
      Correctness: Number(toPercentValue(s.avg_correctness).toFixed(1)),
      'Citas prec.': Number(toPercentValue(s.avg_citation_precision).toFixed(1)),
    }));
  }, [summaries]);

  const latencyBarData = useMemo(() => {
    return summaries.map((s) => ({
      name: formatShortModel(s.model_id),
      fullName: s.model_id,
      'Latencia media (ms)': Math.round(s.avg_latency_ms),
      'Latencia P95 (ms)': Math.round(s.p95_latency_ms),
    }));
  }, [summaries]);

  const scatterYDomain = useMemo<[number, number]>(() => {
    if (summaries.length === 0) return [0, 100];
    const values = summaries.map((s) => toPercentValue(s.avg_quality_score));
    const minVal = Math.min(...values);
    const low = Math.max(0, Math.floor((minVal - 8) / 5) * 5);
    return [low === 100 ? 90 : low, 100];
  }, [summaries]);

  const rotateXAxis = summaries.length > 4;

  const scatterSeries = useMemo(() => {
    return summaries.map((s, idx) => ({
      key: `${s.provider}::${s.model_id}`,
      label: formatShortModel(s.model_id),
      color: SERIES_COLORS[idx % SERIES_COLORS.length],
      data: [
        {
          model_id: s.model_id,
          provider: s.provider,
          cost10k: Number(s.projected_monthly_cost_10k_usd.toFixed(4)),
          quality: Number(toPercentValue(s.avg_quality_score).toFixed(1)),
          faithfulness: Number(toPercentValue(s.avg_faithfulness).toFixed(1)),
          hallucination: Number(toPercentValue(s.hallucination_rate).toFixed(1)),
          latency: Math.round(s.avg_latency_ms),
        },
      ],
    }));
  }, [summaries]);

  // Sorted summary rows
  const sortedSummaries = useMemo(() => {
    const copy = [...summaries];
    copy.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === 'string' && typeof bv === 'string') {
        return sortDir === 'asc' ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      const na = av === null ? -Infinity : Number(av);
      const nb = bv === null ? -Infinity : Number(bv);
      return sortDir === 'asc' ? na - nb : nb - na;
    });
    return copy;
  }, [summaries, sortKey, sortDir]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir(key === 'hallucination_rate' || key === 'avg_latency_ms' || key === 'p95_latency_ms' || key === 'projected_monthly_cost_10k_usd' ? 'asc' : 'desc');
    }
  };

  // Detailed results filtering
  const availableModels = useMemo(
    () => Array.from(new Set(results.map((r) => r.model_id))),
    [results]
  );
  const availableCategories = useMemo(
    () => Array.from(new Set(results.map((r) => r.category).filter(Boolean))),
    [results]
  );

  const filteredResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return results.filter((r) => {
      if (modelFilter !== 'all' && r.model_id !== modelFilter) return false;
      if (categoryFilter !== 'all' && r.category !== categoryFilter) return false;
      if (hallucinationFilter === 'only' && !r.hallucination_detected) return false;
      if (hallucinationFilter === 'grounded' && r.hallucination_detected) return false;
      if (
        q &&
        !r.question.toLowerCase().includes(q) &&
        !r.answer.toLowerCase().includes(q) &&
        !r.model_id.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [results, modelFilter, categoryFilter, hallucinationFilter, searchQuery]);

  const handleExport = async (format: 'csv' | 'json') => {
    if (!detail) return;
    setExporting(format);
    setError(null);
    try {
      await api.exportBenchmark(detail.id, format, detail.name);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : `No se pudo exportar el benchmark en formato ${format.toUpperCase()}.`
      );
    } finally {
      setExporting(null);
    }
  };

  if (runs.length === 0 && !loading && !detail) {
    return (
      <div className="animate-fade-in">
        <EmptyState
          icon={<BarChart3 className="h-6 w-6 text-brand-600" />}
          title="Todavía no hay resultados de benchmarks"
          description="Ejecuta tu primera evaluación multi-modelo para desbloquear gráficas de Calidad vs. Coste, detección de alucinaciones y exportación CSV/JSON."
          action={
            <button
              type="button"
              onClick={onGoToBenchmarks}
              className="rounded-xl bg-brand-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-brand-700"
            >
              Ir a Benchmarks
            </button>
          }
        />
      </div>
    );
  }

  return (
    <div className="space-y-5 animate-fade-in">
      {/* Header selector & export bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200/80 bg-white p-4 shadow-card">
        <div className="flex min-w-0 flex-wrap items-center gap-3">
          <label className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Ejecución
          </label>
          <select
            value={effectiveRunId ?? ''}
            onChange={(e) => onSelectRunId(e.target.value)}
            className="max-w-sm rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-900 shadow-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
          >
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.name} ({formatDateTime(r.created_at)})
              </option>
            ))}
          </select>

          {detail && (
            <div className="flex flex-wrap items-center gap-2">
              <RunStatusBadge status={detail.status} />
              <SearchModeBadge mode={detail.search_mode} />
              <span className="text-xs text-slate-500 tabular-nums">
                {detail.total_models} modelos · {detail.total_questions} preguntas ·{' '}
                {formatLatency(detail.duration_ms)}
              </span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!detail || exporting !== null}
            onClick={() => void handleExport('csv')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:opacity-50"
          >
            {exporting === 'csv' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            Exportar CSV
          </button>
          <button
            type="button"
            disabled={!detail || exporting !== null}
            onClick={() => void handleExport('json')}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white shadow-sm transition hover:bg-slate-800 disabled:opacity-50"
          >
            {exporting === 'json' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            Exportar JSON
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {loading ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200/80 bg-white py-20 text-slate-500 shadow-card">
          <Loader2 className="h-7 w-7 animate-spin text-brand-600" />
          <p className="mt-2.5 text-sm font-medium">Cargando métricas y resultados…</p>
        </div>
      ) : detail && kpis ? (
        <>
          {/* Executive KPI Cards */}
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500">Mejor modelo</span>
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-brand-50 text-brand-600">
                  <Trophy className="h-4 w-4" />
                </div>
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span
                  className="truncate text-lg font-bold tracking-tight text-slate-900"
                  title={kpis.best.model_id}
                >
                  {formatShortModel(kpis.best.model_id)}
                </span>
              </div>
              <div className="mt-1.5 flex items-center justify-between gap-2">
                <ProviderBadge provider={kpis.best.provider} />
                <span className="text-xs font-semibold text-brand-700 tabular-nums">
                  Calidad: {formatPercent(kpis.best.avg_quality_score)}
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500">Faithfulness media</span>
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-50 text-emerald-600">
                  <ShieldCheck className="h-4 w-4" />
                </div>
              </div>
              <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
                {formatPercent(kpis.avgFaithfulness)}
              </div>
              <p className="mt-1 text-xs text-slate-500 tabular-nums">
                Precisión media de citas: <strong className="text-slate-700">{formatPercent(kpis.avgCitationPrecision)}</strong>
              </p>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500">Tasa de alucinaciones</span>
                <div
                  className={`flex h-8 w-8 items-center justify-center rounded-lg ${
                    kpis.avgHallucination > 0.15
                      ? 'bg-rose-50 text-rose-600'
                      : 'bg-emerald-50 text-emerald-600'
                  }`}
                >
                  <ShieldAlert className="h-4 w-4" />
                </div>
              </div>
              <div
                className={`mt-2 text-2xl font-bold tracking-tight tabular-nums ${
                  kpis.avgHallucination > 0.15 ? 'text-rose-600' : 'text-slate-900'
                }`}
              >
                {formatPercent(kpis.avgHallucination)}
              </div>
              <p className="mt-1 text-xs text-slate-500">
                Promedio entre {summaries.length} modelo{summaries.length !== 1 ? 's' : ''} evaluado{summaries.length !== 1 ? 's' : ''}
              </p>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-500">Coste proyectado (10k/mes)</span>
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-50 text-amber-600">
                  <Coins className="h-4 w-4" />
                </div>
              </div>
              <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
                {formatMonthlyCost(kpis.avgMonthlyCost)}
              </div>
              <p className="mt-1 text-xs text-slate-500 tabular-nums">
                Rango: {formatMonthlyCost(kpis.minCost)} – {formatMonthlyCost(kpis.maxCost)}
              </p>
            </div>
          </div>

          {/* Charts Grid */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {/* ScatterChart: Calidad vs Coste mensual 10k */}
            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card xl:col-span-2">
              <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Calidad vs. Coste mensual (10k consultas)
                  </h2>
                  <p className="text-xs text-slate-500">
                    Frontera de Pareto: arriba a la izquierda = mayor calidad por menor coste proyectado (tamaño proporcional a latencia media).
                  </p>
                </div>
              </div>
              <div className="h-[340px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 12, right: 28, bottom: 32, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                    <XAxis
                      type="number"
                      dataKey="cost10k"
                      name="Coste 10k/mes"
                      tickFormatter={(v) => `$${v}`}
                      tick={{ fontSize: 11, fill: tickColor }}
                      label={{
                        value: 'Coste mensual proyectado (USD / 10k consultas)',
                        position: 'insideBottom',
                        offset: -20,
                        style: { fontSize: 11, fill: tickColor },
                      }}
                    />
                    <YAxis
                      type="number"
                      dataKey="quality"
                      name="Calidad"
                      domain={scatterYDomain}
                      padding={{ top: 18, bottom: 12 }}
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 11, fill: tickColor }}
                      label={{
                        value: 'Calidad media (%)',
                        angle: -90,
                        position: 'insideLeft',
                        style: { fontSize: 11, fill: tickColor },
                      }}
                    />
                    <ZAxis type="number" dataKey="latency" range={[140, 480]} name="Latencia" />
                    <Tooltip
                      cursor={{ strokeDasharray: '3 3', stroke: '#94a3b8' }}
                      content={({ active, payload }) => {
                        if (!active || !payload || payload.length === 0) return null;
                        const d = payload[0].payload as {
                          model_id: string;
                          provider: string;
                          cost10k: number;
                          quality: number;
                          faithfulness: number;
                          hallucination: number;
                          latency: number;
                        };
                        return (
                          <div className="rounded-xl border border-slate-200 bg-white p-3 text-xs shadow-panel">
                            <div className="font-semibold text-slate-900">{d.model_id}</div>
                            <div className="mb-2 text-[11px] text-slate-500">{d.provider}</div>
                            <div className="space-y-1 tabular-nums">
                              <div className="flex justify-between gap-4">
                                <span className="text-slate-500">Calidad media:</span>
                                <strong className="text-brand-700">{d.quality}%</strong>
                              </div>
                              <div className="flex justify-between gap-4">
                                <span className="text-slate-500">Faithfulness:</span>
                                <strong className="text-emerald-700">{d.faithfulness}%</strong>
                              </div>
                              <div className="flex justify-between gap-4">
                                <span className="text-slate-500">Alucinaciones:</span>
                                <strong className={d.hallucination > 0 ? 'text-rose-600' : 'text-emerald-700'}>
                                  {d.hallucination}%
                                </strong>
                              </div>
                              <div className="flex justify-between gap-4">
                                <span className="text-slate-500">Coste 10k/mes:</span>
                                <strong className="text-amber-700">{formatMonthlyCost(d.cost10k)}</strong>
                              </div>
                              <div className="flex justify-between gap-4">
                                <span className="text-slate-500">Latencia media:</span>
                                <strong className="text-slate-800">{formatLatency(d.latency)}</strong>
                              </div>
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Legend
                      verticalAlign="top"
                      align="right"
                      height={32}
                      wrapperStyle={{ fontSize: 12, paddingBottom: 8 }}
                    />
                    {scatterSeries.map((series) => (
                      <Scatter
                        key={series.key}
                        name={series.label}
                        data={series.data}
                        fill={series.color}
                        fillOpacity={0.9}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* BarChart: Métricas de calidad */}
            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="mb-4">
                <h2 className="text-sm font-semibold text-slate-900">
                  Métricas de calidad por modelo
                </h2>
                <p className="text-xs text-slate-500">
                  Comparativa de Faithfulness, Relevance, Correctness y Precisión de citas (0–100%).
                </p>
              </div>
              <div className={rotateXAxis ? 'h-[350px] w-full' : 'h-[310px] w-full'}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={qualityBarData}
                    margin={{ top: 10, right: 16, bottom: rotateXAxis ? 56 : 12, left: 32 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                    <XAxis
                      dataKey="name"
                      interval={0}
                      height={rotateXAxis ? 62 : 30}
                      angle={rotateXAxis ? -25 : 0}
                      textAnchor={rotateXAxis ? 'end' : 'middle'}
                      tick={{ fontSize: 11, fill: xTickColor }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 11, fill: tickColor }}
                    />
                    <Tooltip
                      formatter={(value: number) => [`${value}%`, undefined]}
                      contentStyle={{ fontSize: 12 }}
                    />
                    <Legend
                      verticalAlign="top"
                      height={30}
                      iconType="square"
                      wrapperStyle={{ fontSize: 11, paddingBottom: 8 }}
                    />
                    <Bar dataKey="Faithfulness" fill="#4F46E5" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Relevance" fill="#0EA5E9" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Correctness" fill="#10B981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Citas prec." fill="#F59E0B" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* BarChart: Latencia media vs P95 */}
            <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-card">
              <div className="mb-4 flex items-start justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-900">
                    Latencia media vs. P95 (ms)
                  </h2>
                  <p className="text-xs text-slate-500">
                    Tiempo de respuesta extremo a extremo incluyendo retrieval híbrido y generación.
                  </p>
                </div>
                <div className="inline-flex shrink-0 rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px] font-medium">
                  <button
                    type="button"
                    onClick={() => setLatencyScale('linear')}
                    className={`rounded-md px-2 py-0.5 transition ${
                      latencyScale === 'linear'
                        ? 'bg-white text-brand-700 shadow-sm'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                  >
                    Lineal
                  </button>
                  <button
                    type="button"
                    onClick={() => setLatencyScale('log')}
                    className={`rounded-md px-2 py-0.5 transition ${
                      latencyScale === 'log'
                        ? 'bg-white text-brand-700 shadow-sm'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                  >
                    Log
                  </button>
                </div>
              </div>
              <div className={rotateXAxis ? 'h-[350px] w-full' : 'h-[310px] w-full'}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={latencyBarData}
                    margin={{ top: 10, right: 16, bottom: rotateXAxis ? 56 : 12, left: 32 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                    <XAxis
                      dataKey="name"
                      interval={0}
                      height={rotateXAxis ? 62 : 30}
                      angle={rotateXAxis ? -25 : 0}
                      textAnchor={rotateXAxis ? 'end' : 'middle'}
                      tick={{ fontSize: 11, fill: xTickColor }}
                    />
                    <YAxis
                      scale={latencyScale}
                      domain={latencyScale === 'log' ? [50, 'auto'] : [0, 'auto']}
                      allowDataOverflow={false}
                      tickFormatter={(v) => `${v}`}
                      tick={{ fontSize: 11, fill: tickColor }}
                    />
                    <Tooltip
                      formatter={(value: number) => [`${formatNumber(value)} ms`, undefined]}
                      contentStyle={{ fontSize: 12 }}
                    />
                    <Legend
                      verticalAlign="top"
                      height={30}
                      iconType="square"
                      wrapperStyle={{ fontSize: 11, paddingBottom: 8 }}
                    />
                    <Bar dataKey="Latencia media (ms)" fill="#4F46E5" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Latencia P95 (ms)" fill="#E11D48" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Sortable Comparison Summary Table */}
          <div className="overflow-hidden rounded-xl border border-slate-200/80 bg-white shadow-card">
            <div className="border-b border-slate-200/80 px-5 py-3.5">
              <h2 className="text-sm font-semibold text-slate-900">
                Tabla comparativa por modelo
              </h2>
              <p className="text-xs text-slate-500">
                Haz clic en cualquier encabezado para ordenar las métricas.
              </p>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200/80 bg-slate-50/80 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  <tr>
                    <SortHeader label="Modelo" col="model_id" activeCol={sortKey} dir={sortDir} onSort={handleSort} align="left" />
                    <SortHeader label="Calidad" col="avg_quality_score" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Faithfulness" col="avg_faithfulness" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Relevance" col="avg_relevance" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Correctness" col="avg_correctness" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Citas prec." col="avg_citation_precision" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Abstención" col="abstention_accuracy" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Alucinaciones" col="hallucination_rate" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Lat. med." col="avg_latency_ms" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="P95" col="p95_latency_ms" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="10k/mes" col="projected_monthly_cost_10k_usd" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                    <SortHeader label="Calidad/$" col="quality_per_dollar" activeCol={sortKey} dir={sortDir} onSort={handleSort} />
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sortedSummaries.map((s: ModelBenchmarkSummary) => (
                    <tr key={`${s.provider}::${s.model_id}`} className="transition hover:bg-slate-50/70">
                      <td className="px-4 py-3">
                        <div className="flex flex-col gap-1">
                          <span className="font-semibold text-slate-900 whitespace-nowrap" title={s.model_id}>
                            {formatShortModel(s.model_id)}
                          </span>
                          <div className="flex items-center gap-1.5">
                            <ProviderBadge provider={s.provider} />
                            <span className="text-[10px] text-slate-400 tabular-nums">
                              {formatNumber(s.total_tokens_in + s.total_tokens_out)} tok
                            </span>
                          </div>
                        </div>
                      </td>
                      <td className="px-3 py-3 text-right">
                        <ScorePill value={s.avg_quality_score} />
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {formatPercent(s.avg_faithfulness)}
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {formatPercent(s.avg_relevance)}
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {formatPercent(s.avg_correctness)}
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {formatPercent(s.avg_citation_precision)}
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {formatPercent(s.abstention_accuracy)}
                      </td>
                      <td className="px-3 py-3 text-right">
                        <ScorePill value={s.hallucination_rate} invert />
                      </td>
                      <td className="px-3 py-3 text-right text-slate-600 tabular-nums whitespace-nowrap">
                        {formatLatency(s.avg_latency_ms)}
                      </td>
                      <td className="px-3 py-3 text-right text-slate-600 tabular-nums whitespace-nowrap">
                        {formatLatency(s.p95_latency_ms)}
                      </td>
                      <td className="px-3 py-3 text-right font-semibold text-amber-700 tabular-nums whitespace-nowrap">
                        {formatMonthlyCost(s.projected_monthly_cost_10k_usd)}
                      </td>
                      <td className="px-3 py-3 text-right font-medium text-slate-700 tabular-nums">
                        {s.quality_per_dollar !== null &&
                        Number.isFinite(s.quality_per_dollar) &&
                        s.quality_per_dollar > 0
                          ? s.quality_per_dollar.toFixed(1)
                          : '∞'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Detailed per-question × model inspection table */}
          <div className="overflow-hidden rounded-xl border border-slate-200/80 bg-white shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200/80 px-5 py-3.5">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Inspección detallada por pregunta y modelo ({filteredResults.length}/{results.length})
                </h2>
                <p className="text-xs text-slate-500">
                  Expande cualquier fila para auditar la respuesta, citas verificadas y razonamiento del juez.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Buscar pregunta o respuesta…"
                    className="w-48 rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-2.5 text-xs text-slate-800 focus:border-brand-500 focus:outline-none"
                  />
                </div>
                <select
                  value={modelFilter}
                  onChange={(e) => setModelFilter(e.target.value)}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-brand-500 focus:outline-none"
                >
                  <option value="all">Todos los modelos</option>
                  {availableModels.map((m) => (
                    <option key={m} value={m}>
                      {formatShortModel(m)}
                    </option>
                  ))}
                </select>
                <select
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value)}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-brand-500 focus:outline-none"
                >
                  <option value="all">Todas las categorías</option>
                  {availableCategories.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
                <select
                  value={hallucinationFilter}
                  onChange={(e) =>
                    setHallucinationFilter(e.target.value as 'all' | 'only' | 'grounded')
                  }
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-brand-500 focus:outline-none"
                >
                  <option value="all">Estado: Todos</option>
                  <option value="only">Solo alucinaciones</option>
                  <option value="grounded">Solo Grounded</option>
                </select>
              </div>
            </div>

            {filteredResults.length === 0 ? (
              <p className="py-10 text-center text-sm text-slate-500">
                Ningún resultado coincide con los filtros aplicados.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-200/80 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="w-8 px-3 py-3" />
                      <th className="px-3 py-3">Pregunta</th>
                      <th className="px-3 py-3">Modelo</th>
                      <th className="px-3 py-3">Estado</th>
                      <th className="px-3 py-3 text-right">Faith.</th>
                      <th className="px-3 py-3 text-right">Rel.</th>
                      <th className="px-3 py-3 text-right">Corr.</th>
                      <th className="px-3 py-3 text-right">Citas</th>
                      <th className="px-3 py-3 text-center">Abstención</th>
                      <th className="px-3 py-3 text-right">Latencia</th>
                      <th className="px-4 py-3 text-right">Coste</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredResults.map((row: BenchmarkResultItem) => {
                      const expanded = expandedRowId === row.id;
                      return (
                        <Fragment key={row.id}>
                          <tr
                            onClick={() => setExpandedRowId(expanded ? null : row.id)}
                            className={`cursor-pointer transition ${
                              expanded ? 'bg-brand-50/40' : 'hover:bg-slate-50/80'
                            }`}
                          >
                            <td className="px-3 py-3 text-slate-400">
                              {expanded ? (
                                <ChevronDown className="h-4 w-4 text-brand-600" />
                              ) : (
                                <ChevronRight className="h-4 w-4" />
                              )}
                            </td>
                            <td className="max-w-xs px-3 py-3">
                              <div className="truncate font-medium text-slate-900" title={row.question}>
                                {row.question}
                              </div>
                              <div className="mt-0.5 flex items-center gap-1.5 text-[10px] text-slate-500">
                                <span className="rounded bg-slate-100 px-1.5 py-0.5 font-medium">
                                  {row.category}
                                </span>
                                {row.is_unanswerable && (
                                  <span className="rounded bg-amber-50 px-1.5 py-0.5 font-medium text-amber-700 ring-1 ring-inset ring-amber-200">
                                    No respondible
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="px-3 py-3">
                              <span className="font-medium text-slate-800 whitespace-nowrap">
                                {formatShortModel(row.model_id)}
                              </span>
                            </td>
                            <td className="px-3 py-3">
                              {row.error ? (
                                <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
                                  <XCircle className="h-3 w-3" />
                                  Error
                                </span>
                              ) : (
                                <HallucinationBadge
                                  detected={row.hallucination_detected}
                                  falseAbstention={row.abstained && !row.is_unanswerable}
                                />
                              )}
                            </td>
                            <td className="px-3 py-3 text-right">
                              <ScorePill value={row.faithfulness} decimals={0} />
                            </td>
                            <td className="px-3 py-3 text-right tabular-nums text-slate-700 font-medium">
                              {formatPercent(row.relevance, 0)}
                            </td>
                            <td className="px-3 py-3 text-right tabular-nums text-slate-700 font-medium">
                              {formatPercent(row.correctness, 0)}
                            </td>
                            <td className="px-3 py-3 text-right tabular-nums text-slate-700">
                              <span className={row.invalid_citations > 0 ? 'font-semibold text-rose-600' : ''}>
                                {row.valid_citations}/{row.total_citations}
                              </span>
                            </td>
                            <td className="px-3 py-3 text-center">
                              {row.is_unanswerable || row.abstained ? (
                                row.abstention_correct === true ? (
                                  <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                                    <CheckCircle2 className="h-3.5 w-3.5" />
                                    OK
                                  </span>
                                ) : row.abstention_correct === false ? (
                                  <span className="inline-flex items-center gap-1 text-rose-600 font-medium">
                                    <AlertTriangle className="h-3.5 w-3.5" />
                                    Falló
                                  </span>
                                ) : (
                                  <span className="text-amber-700">Sí</span>
                                )
                              ) : (
                                <span className="text-slate-300">—</span>
                              )}
                            </td>
                            <td className="px-3 py-3 text-right text-slate-600 tabular-nums whitespace-nowrap">
                              {formatLatency(row.latency_ms)}
                            </td>
                            <td className="px-4 py-3 text-right text-slate-700 font-medium tabular-nums whitespace-nowrap">
                              {formatUsd(row.cost_usd)}
                            </td>
                          </tr>

                          {expanded && (
                            <tr className="bg-slate-50/80">
                              <td colSpan={11} className="px-6 py-4">
                                {row.error && (
                                  <div className="mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                                    <strong>Error del modelo:</strong> {row.error}
                                  </div>
                                )}
                                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                                  <div className="space-y-3">
                                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                                      <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                                        Respuesta generada
                                      </div>
                                      <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                                        {row.answer || '—'}
                                      </p>
                                    </div>
                                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                                      <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                                        Respuesta esperada (Golden)
                                      </div>
                                      <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
                                        {row.expected_answer || 'No especificada.'}
                                      </p>
                                    </div>
                                  </div>

                                  <div className="space-y-3">
                                    <div className="rounded-xl border border-brand-200/70 bg-brand-50/40 p-3.5">
                                      <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-brand-700">
                                        Razonamiento del Juez LLM
                                      </div>
                                      <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
                                        {row.reasoning || 'Sin razonamiento adicional registrado.'}
                                      </p>
                                    </div>

                                    <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                                      <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                                        <BookOpen className="h-3.5 w-3.5 text-brand-500" />
                                        Citas ({row.citations.length}) · Precisión{' '}
                                        {formatPercent(row.citation_precision)}
                                      </div>
                                      {row.citations.length === 0 ? (
                                        <p className="text-xs text-slate-400">
                                          Sin citas registradas en esta respuesta.
                                        </p>
                                      ) : (
                                        <div className="space-y-1.5">
                                          {row.citations.map((c, ci) => (
                                            <div
                                              key={`${c.chunk_id}-${ci}`}
                                              className="rounded-lg border border-slate-200/80 bg-slate-50 px-2.5 py-2 text-[11px]"
                                            >
                                              <div className="flex items-center justify-between gap-2">
                                                <span className="font-semibold text-slate-800">
                                                  [{c.index}] {c.filename}
                                                </span>
                                                <span className="text-slate-500 tabular-nums">
                                                  pág. {c.page_number}
                                                </span>
                                              </div>
                                              {c.excerpt && (
                                                <p className="mt-1 text-slate-600 line-clamp-2">
                                                  “{c.excerpt}”
                                                </p>
                                              )}
                                            </div>
                                          ))}
                                        </div>
                                      )}
                                    </div>

                                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-500 tabular-nums">
                                      <span>
                                        Tokens: <strong className="text-slate-700">{formatNumber(row.tokens_in)} in</strong> /{' '}
                                        <strong className="text-slate-700">{formatNumber(row.tokens_out)} out</strong>
                                      </span>
                                      <span>
                                        Retrieval: <strong className="text-slate-700">{formatLatency(row.retrieval_latency_ms)}</strong>
                                      </span>
                                      <span>
                                        10k/mes: <strong className="text-amber-700">{formatMonthlyCost(row.projected_monthly_cost_10k_usd)}</strong>
                                      </span>
                                    </div>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      ) : null}
    </div>
  );
}

function SortHeader({
  label,
  col,
  activeCol,
  dir,
  onSort,
  align = 'right',
}: {
  label: string;
  col: SortKey;
  activeCol: SortKey;
  dir: 'asc' | 'desc';
  onSort: (col: SortKey) => void;
  align?: 'left' | 'right';
}) {
  const active = activeCol === col;
  return (
    <th className={`px-3 py-3 ${align === 'left' ? 'px-4 text-left' : 'text-right'}`}>
      <button
        type="button"
        onClick={() => onSort(col)}
        className={`inline-flex items-center gap-1 whitespace-nowrap transition hover:text-slate-900 ${
          active ? 'text-brand-700' : ''
        }`}
      >
        <span>{label}</span>
        {active ? (
          dir === 'asc' ? (
            <ArrowUp className="h-3 w-3" />
          ) : (
            <ArrowDown className="h-3 w-3" />
          )
        ) : (
          <ArrowUpDown className="h-3 w-3 opacity-40" />
        )}
      </button>
    </th>
  );
}

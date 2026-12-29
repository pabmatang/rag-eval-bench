import { useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  FileText,
  FlaskConical,
  Menu,
  MessageSquareText,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import type { HealthResponse } from '../types/api';
import { formatShortModel } from '../utils/format';

export type NavRoute = 'copilot' | 'documents' | 'benchmarks' | 'results';

interface LayoutProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  health: HealthResponse | null;
  healthError: string | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
  documentCount: number;
  benchmarkCount: number;
  isDark: boolean;
  onToggleTheme: () => void;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavRoute;
  label: string;
  description: string;
  icon: typeof MessageSquareText;
}> = [
  {
    id: 'copilot',
    label: 'Copiloto RAG',
    description: 'Consultas con citas y trazas RRF',
    icon: MessageSquareText,
  },
  {
    id: 'documents',
    label: 'Documentos',
    description: 'Ingesta PDF e inspector de chunks',
    icon: FileText,
  },
  {
    id: 'benchmarks',
    label: 'Benchmarks',
    description: 'Evaluación multi-modelo y datasets',
    icon: FlaskConical,
  },
  {
    id: 'results',
    label: 'Resultados & Evals',
    description: 'Calidad, alucinaciones y costes',
    icon: BarChart3,
  },
];

const ROUTE_META: Record<NavRoute, { title: string; subtitle: string }> = {
  copilot: {
    title: 'Copiloto RAG',
    subtitle: 'Recuperación híbrida con citas verificadas, scoring RRF y control de costes por consulta.',
  },
  documents: {
    title: 'Documentos',
    subtitle: 'Gestiona tu base documental PDF, genera embeddings y audita los chunks indexados.',
  },
  benchmarks: {
    title: 'Benchmarks',
    subtitle: 'Configura y ejecuta evaluaciones reproducibles entre múltiples modelos sobre golden datasets.',
  },
  results: {
    title: 'Resultados & Evals',
    subtitle: 'Analiza Faithfulness, alucinaciones, latencia P95 y proyección mensual a 10k consultas.',
  },
};

export function Layout({
  activeRoute,
  onNavigate,
  health,
  healthError,
  healthLoading,
  onRefreshHealth,
  documentCount,
  benchmarkCount,
  isDark,
  onToggleTheme,
  children,
}: LayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const isHealthy = health?.status === 'ok';
  const pgvectorActive = health?.database_dialect === 'postgresql' && health?.database_connected;
  const dbOk = Boolean(health?.database_connected);

  const meta = ROUTE_META[activeRoute];

  const handleNavClick = (id: NavRoute) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  return (
    <div className="flex h-full min-h-screen bg-slate-50 text-slate-900">
      {/* Mobile overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-900/40 backdrop-blur-[1px] lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-slate-200 bg-white transition-all duration-200 lg:static lg:z-auto ${
          collapsed ? 'lg:w-[76px]' : 'lg:w-64'
        } ${mobileOpen ? 'w-72 translate-x-0' : 'w-72 -translate-x-full lg:translate-x-0'}`}
      >
        {/* Brand header */}
        <div className="flex h-16 shrink-0 items-center justify-between border-b border-slate-200/80 px-4">
          <button
            type="button"
            onClick={() => handleNavClick('copilot')}
            className="flex items-center gap-2.5 overflow-hidden text-left focus:outline-none"
          >
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-brand-600 text-white shadow-sm ring-1 ring-brand-700/20">
              <Sparkles className="h-[18px] w-[18px]" />
            </div>
            {(!collapsed || mobileOpen) && (
              <div className="min-w-0">
                <div className="truncate text-[15px] font-bold tracking-tight text-slate-900">
                  rag-eval-bench
                </div>
                <div className="truncate text-[11px] font-medium text-slate-500">
                  Eval Suite · B2B RAG
                </div>
              </div>
            )}
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600 lg:hidden"
            aria-label="Cerrar menú"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Nav list */}
        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4" aria-label="Navegación principal">
          {(!collapsed || mobileOpen) && (
            <div className="mb-2 px-2.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Espacio de trabajo
            </div>
          )}
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeRoute === item.id;
            const countBadge =
              item.id === 'documents' && documentCount > 0
                ? documentCount
                : item.id === 'results' && benchmarkCount > 0
                  ? benchmarkCount
                  : null;

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavClick(item.id)}
                title={collapsed ? item.label : undefined}
                className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-all ${
                  active
                    ? 'bg-brand-50 text-brand-700 ring-1 ring-inset ring-brand-200/80'
                    : 'text-slate-600 hover:bg-slate-100/80 hover:text-slate-900'
                }`}
              >
                <Icon
                  className={`h-[18px] w-[18px] shrink-0 transition-colors ${
                    active ? 'text-brand-600' : 'text-slate-400 group-hover:text-slate-600'
                  }`}
                />
                {(!collapsed || mobileOpen) && (
                  <div className="flex min-w-0 flex-1 items-center justify-between gap-2">
                    <span className="truncate text-sm font-medium">{item.label}</span>
                    {countBadge !== null && (
                      <span
                        className={`rounded-full px-1.5 py-0.5 text-[11px] font-semibold tabular-nums ${
                          active
                            ? 'bg-brand-100 text-brand-700'
                            : 'bg-slate-100 text-slate-600 group-hover:bg-slate-200/80'
                        }`}
                      >
                        {countBadge}
                      </span>
                    )}
                  </div>
                )}
              </button>
            );
          })}
        </nav>

        {/* Sidebar footer */}
        <div className="border-t border-slate-200/80 p-3">
          {(!collapsed || mobileOpen) && health && (
            <div className="mb-2.5 rounded-xl bg-slate-50 p-3 ring-1 ring-inset ring-slate-200/70">
              <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
                <span>Modelo por defecto</span>
                <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] text-slate-600 ring-1 ring-slate-200">
                  v{health.version}
                </span>
              </div>
              <div className="mt-1 truncate text-xs font-semibold text-slate-800" title={health.default_model}>
                {formatShortModel(health.default_model)}
              </div>
              <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-slate-500">
                <Activity className="h-3 w-3 text-brand-500" />
                <span>Modo LLM:</span>
                <span className="font-medium capitalize text-slate-700">{health.llm_provider}</span>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={() => setCollapsed((prev) => !prev)}
            className="hidden w-full items-center justify-center gap-2 rounded-lg px-2.5 py-2 text-xs font-medium text-slate-500 transition hover:bg-slate-100 hover:text-slate-700 lg:flex"
            title={collapsed ? 'Expandir barra lateral' : 'Contraer barra lateral'}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <>
                <PanelLeftClose className="h-4 w-4" />
                <span>Contraer menú</span>
              </>
            )}
          </button>
        </div>
      </aside>

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top header */}
        <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-slate-200/80 bg-white/95 px-4 backdrop-blur supports-[backdrop-filter]:bg-white/80 sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 hover:text-slate-700 lg:hidden"
              aria-label="Abrir menú"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <h1 className="truncate text-base font-semibold tracking-tight text-slate-900 sm:text-lg">
                {meta.title}
              </h1>
              <p className="hidden truncate text-xs text-slate-500 md:block">{meta.subtitle}</p>
            </div>
          </div>

          {/* Live Health Indicator */}
          <div className="flex shrink-0 items-center gap-2">
            {health ? (
              <div className="hidden items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs sm:flex">
                <span
                  className={`h-2 w-2 rounded-full ${
                    isHealthy ? 'bg-emerald-500' : 'bg-amber-500'
                  }`}
                />
                <span className="font-medium text-slate-700">
                  {isHealthy ? 'API online' : health.status}
                </span>
                <span className="text-slate-300">|</span>
                <span className="inline-flex items-center gap-1 text-slate-600" title="Estado base de datos">
                  <Database className={`h-3 w-3 ${dbOk ? 'text-emerald-600' : 'text-amber-500'}`} />
                  DB: {health.database_dialect}
                </span>
                <span className="text-slate-300">|</span>
                <span
                  className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                    pgvectorActive
                      ? 'border-emerald-200 bg-emerald-100 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300'
                      : dbOk
                        ? 'border-amber-200 bg-amber-100 text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-300'
                        : 'border-rose-200 bg-rose-100 text-rose-800 dark:border-rose-500/30 dark:bg-rose-500/15 dark:text-rose-300'
                  }`}
                >
                  {pgvectorActive
                    ? 'PostgreSQL + pgvector'
                    : dbOk
                      ? health.database_dialect.includes('d1')
                        ? 'D1 SQLite + FTS5'
                        : 'SQLite local'
                      : 'DB Off'}
                </span>
                <span
                  className={`hidden rounded-full border px-2 py-0.5 text-[11px] font-medium xl:inline-flex ${
                    (health.active_real_models ?? 0) > 0
                      ? 'border-emerald-200 bg-emerald-100 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300'
                      : 'border-brand-200 bg-brand-100 text-brand-700 dark:border-indigo-500/30 dark:bg-indigo-500/20 dark:text-indigo-200'
                  }`}
                >
                  {(health.active_real_models ?? 0) > 0
                    ? `LLM: live (${health.active_real_models} reales)`
                    : `LLM: ${health.llm_provider}`}
                </span>
              </div>
            ) : healthError ? (
              <div
                className="flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-3 py-1 text-xs font-medium text-rose-700"
                title={healthError}
              >
                <span className="h-2 w-2 rounded-full bg-rose-500" />
                <span className="hidden sm:inline">Backend desconectado</span>
                <span className="sm:hidden">Offline</span>
              </div>
            ) : (
              <div className="flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs text-slate-500">
                <span className="h-2 w-2 animate-pulse rounded-full bg-slate-400" />
                <span>Conectando…</span>
              </div>
            )}

            <button
              type="button"
              onClick={onToggleTheme}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
              title={isDark ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro'}
              aria-label={isDark ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro'}
            >
              {isDark ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-400" />
                  <span className="hidden md:inline">Claro</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-brand-600" />
                  <span className="hidden md:inline">Oscuro</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={healthLoading}
              className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-500 transition hover:bg-slate-50 hover:text-slate-700 disabled:opacity-50"
              title="Actualizar estado del servidor"
              aria-label="Actualizar estado del servidor"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`} />
            </button>
          </div>
        </header>

        {/* Scrollable page body */}
        <main className="flex-1 overflow-y-auto px-4 py-5 sm:px-6 sm:py-6">
          <div className="mx-auto w-full max-w-[1440px]">{children}</div>
        </main>
      </div>
    </div>
  );
}

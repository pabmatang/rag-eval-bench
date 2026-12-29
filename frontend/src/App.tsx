import { useCallback, useEffect, useState } from 'react';
import { Layout, type NavRoute } from './components/Layout';
import { CopilotPage } from './pages/CopilotPage';
import { DocumentsPage } from './pages/DocumentsPage';
import { BenchmarksPage } from './pages/BenchmarksPage';
import { ResultsPage } from './pages/ResultsPage';
import { api, ApiError } from './services/api';
import type {
  BenchmarkRunDetail,
  BenchmarkRunSummary,
  DocumentResponse,
  HealthResponse,
  ModelInfo,
} from './types/api';

function getErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) return err.detail;
  if (err instanceof Error && err.message) return err.message;
  return fallback;
}

export default function App() {
  const [activeRoute, setActiveRoute] = useState<NavRoute>('copilot');
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    const saved = window.localStorage.getItem('rag-eval-bench-theme');
    if (saved === 'dark') return true;
    if (saved === 'light') return false;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
    window.localStorage.setItem('rag-eval-bench-theme', isDark ? 'dark' : 'light');
  }, [isDark]);

  // Backend health
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);

  // Documents
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [docsLoading, setDocsLoading] = useState(false);
  const [docsError, setDocsError] = useState<string | null>(null);

  // Models catalog
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);

  // Benchmarks history & active selection
  const [runs, setRuns] = useState<BenchmarkRunSummary[]>([]);
  const [runsLoading, setRunsLoading] = useState(false);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [latestRunDetail, setLatestRunDetail] = useState<BenchmarkRunDetail | null>(null);

  const fetchHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const res = await api.getHealth();
      setHealth(res);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(getErrorMessage(err, 'Backend no disponible'));
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const fetchDocuments = useCallback(async () => {
    setDocsLoading(true);
    try {
      const res = await api.listDocuments();
      setDocuments(res.documents);
      setDocsError(null);
    } catch (err) {
      setDocsError(getErrorMessage(err, 'No se pudieron cargar los documentos.'));
    } finally {
      setDocsLoading(false);
    }
  }, []);

  const fetchModels = useCallback(async () => {
    setModelsLoading(true);
    try {
      const res = await api.listModels();
      setModels(res.models);
    } catch {
      // Models catalog error is handled gracefully inside Benchmarks/Copilot UI
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const fetchRuns = useCallback(async () => {
    setRunsLoading(true);
    try {
      const res = await api.listBenchmarks();
      setRuns(res.runs);
      setSelectedRunId((curr) => {
        if (curr && res.runs.some((r) => r.id === curr)) return curr;
        return res.runs[0]?.id ?? null;
      });
    } catch {
      // Handled gracefully when API is unreachable
    } finally {
      setRunsLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchHealth();
    void fetchDocuments();
    void fetchModels();
    void fetchRuns();

    const interval = window.setInterval(() => {
      void fetchHealth();
    }, 30000);
    return () => window.clearInterval(interval);
  }, [fetchHealth, fetchDocuments, fetchModels, fetchRuns]);

  const handleBenchmarkCompleted = (run: BenchmarkRunDetail) => {
    setLatestRunDetail(run);
    setSelectedRunId(run.id);
    setActiveRoute('results');
  };

  const handleOpenRunResults = (runId: string) => {
    setSelectedRunId(runId);
    if (latestRunDetail && latestRunDetail.id !== runId) {
      setLatestRunDetail(null);
    }
    setActiveRoute('results');
  };

  return (
    <Layout
      activeRoute={activeRoute}
      onNavigate={setActiveRoute}
      health={health}
      healthError={healthError}
      healthLoading={healthLoading}
      onRefreshHealth={() => void fetchHealth()}
      documentCount={documents.length}
      benchmarkCount={runs.length}
      isDark={isDark}
      onToggleTheme={() => setIsDark((prev) => !prev)}
    >
      {activeRoute === 'copilot' && (
        <CopilotPage
          documents={documents}
          models={models}
          onGoToDocuments={() => setActiveRoute('documents')}
        />
      )}

      {activeRoute === 'documents' && (
        <DocumentsPage
          documents={documents}
          loading={docsLoading}
          error={docsError}
          onRefresh={fetchDocuments}
        />
      )}

      {activeRoute === 'benchmarks' && (
        <BenchmarksPage
          documents={documents}
          models={models}
          modelsLoading={modelsLoading}
          runs={runs}
          runsLoading={runsLoading}
          onRefreshRuns={fetchRuns}
          onBenchmarkCompleted={handleBenchmarkCompleted}
          onOpenRunResults={handleOpenRunResults}
        />
      )}

      {activeRoute === 'results' && (
        <ResultsPage
          runs={runs}
          selectedRunId={selectedRunId}
          initialRunDetail={latestRunDetail}
          isDark={isDark}
          onSelectRunId={(id) => {
            if (latestRunDetail && latestRunDetail.id !== id) {
              setLatestRunDetail(null);
            }
            setSelectedRunId(id);
          }}
          onGoToBenchmarks={() => setActiveRoute('benchmarks')}
        />
      )}
    </Layout>
  );
}

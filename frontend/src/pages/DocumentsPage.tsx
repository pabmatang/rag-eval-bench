import { useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Eye,
  FileText,
  Hash,
  Layers,
  Loader2,
  Search,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type { ChunkPreview, DocumentResponse } from '../types/api';
import { formatBytes, formatDateTime, formatNumber } from '../utils/format';
import { EmptyState, ErrorBanner } from '../components/EmptyState';

interface DocumentsPageProps {
  documents: DocumentResponse[];
  loading: boolean;
  error: string | null;
  onRefresh: () => Promise<void>;
}

export function DocumentsPage({ documents, loading, error, onRefresh }: DocumentsPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [loadingSampleKey, setLoadingSampleKey] = useState<'architecture' | 'convenio' | 'all' | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Slide-over chunk inspector
  const [inspectDoc, setInspectDoc] = useState<DocumentResponse | null>(null);
  const [chunks, setChunks] = useState<ChunkPreview[]>([]);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [chunksError, setChunksError] = useState<string | null>(null);
  const [chunkSearch, setChunkSearch] = useState('');
  const [pageFilter, setPageFilter] = useState<string>('all');

  const totals = useMemo(() => {
    return documents.reduce(
      (acc, d) => ({
        pages: acc.pages + d.page_count,
        chunks: acc.chunks + d.chunk_count,
        bytes: acc.bytes + d.file_size_bytes,
      }),
      { pages: 0, chunks: 0, bytes: 0 }
    );
  }, [documents]);

  const availablePages = useMemo(() => {
    const set = new Set<number>(chunks.map((c) => c.page_number));
    return Array.from(set).sort((a, b) => a - b);
  }, [chunks]);

  const filteredChunks = useMemo(() => {
    const q = chunkSearch.trim().toLowerCase();
    return chunks.filter((c) => {
      if (pageFilter !== 'all' && c.page_number !== Number(pageFilter)) return false;
      if (q && !c.content.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [chunks, chunkSearch, pageFilter]);

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((curr) => (curr === msg ? null : curr)), 4000);
  };

  const handleUploadFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setActionError('Solo se admiten archivos PDF (.pdf).');
      return;
    }

    setUploading(true);
    setActionError(null);
    try {
      const created = await api.uploadDocument(file);
      await onRefresh();
      showToast(`"${created.filename}" indexado correctamente (${created.chunk_count} chunks).`);
    } catch (err) {
      setActionError(
        err instanceof ApiError ? err.detail : 'Error al subir e indexar el documento PDF.'
      );
    } finally {
      setUploading(false);
    }
  };

  const handleLoadSample = async (sample: 'architecture' | 'convenio' | 'all') => {
    setLoadingSampleKey(sample);
    setActionError(null);
    try {
      if (sample === 'all') {
        const res = await api.loadAllSampleDocuments();
        await onRefresh();
        showToast(`${res.total} documentos corporativos demo cargados para RAG multi-documento.`);
      } else {
        const created = await api.loadSampleDocument(sample);
        await onRefresh();
        showToast(
          `Documento demo "${created.filename}" cargado (${created.page_count} págs., ${created.chunk_count} chunks).`
        );
      }
    } catch (err) {
      setActionError(
        err instanceof ApiError ? err.detail : 'No se pudo cargar el documento de demostración.'
      );
    } finally {
      setLoadingSampleKey(null);
    }
  };

  const handleDelete = async (doc: DocumentResponse) => {
    setDeletingId(doc.id);
    setActionError(null);
    try {
      await api.deleteDocument(doc.id);
      setConfirmDeleteId(null);
      if (inspectDoc?.id === doc.id) {
        setInspectDoc(null);
        setChunks([]);
      }
      await onRefresh();
      showToast(`Documento "${doc.filename}" eliminado.`);
    } catch (err) {
      setActionError(
        err instanceof ApiError ? err.detail : 'Error al eliminar el documento.'
      );
    } finally {
      setDeletingId(null);
    }
  };

  const handleInspectChunks = async (doc: DocumentResponse) => {
    setInspectDoc(doc);
    setChunks([]);
    setChunksError(null);
    setChunkSearch('');
    setPageFilter('all');
    setChunksLoading(true);
    try {
      const data = await api.getDocumentChunks(doc.id);
      setChunks(data);
    } catch (err) {
      setChunksError(
        err instanceof ApiError ? err.detail : 'No se pudieron obtener los chunks del documento.'
      );
    } finally {
      setChunksLoading(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  return (
    <div className="space-y-5 animate-fade-in">
      {/* KPI strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <SummaryCard
          label="Documentos indexados"
          value={formatNumber(documents.length)}
          icon={<FileText className="h-4 w-4 text-brand-600" />}
          accent="bg-brand-50"
        />
        <SummaryCard
          label="Total páginas"
          value={formatNumber(totals.pages)}
          icon={<Layers className="h-4 w-4 text-sky-600" />}
          accent="bg-sky-50"
        />
        <SummaryCard
          label="Chunks vectorizados"
          value={formatNumber(totals.chunks)}
          icon={<Hash className="h-4 w-4 text-emerald-600" />}
          accent="bg-emerald-50"
        />
        <SummaryCard
          label="Volumen total"
          value={formatBytes(totals.bytes)}
          icon={<UploadCloud className="h-4 w-4 text-amber-600" />}
          accent="bg-amber-50"
        />
      </div>

      {/* Feedback banners */}
      {toast && (
        <div className="flex items-center justify-between rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            <span>{toast}</span>
          </div>
          <button
            type="button"
            onClick={() => setToast(null)}
            className="text-xs font-medium text-emerald-700 hover:underline"
          >
            Cerrar
          </button>
        </div>
      )}
      {error && <ErrorBanner message={error} onRetry={() => void onRefresh()} />}
      {actionError && <ErrorBanner message={actionError} onDismiss={() => setActionError(null)} />}

      {/* Upload zone + 1-click demo */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => !uploading && fileInputRef.current?.click()}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition lg:col-span-2 ${
            dragActive
              ? 'border-brand-500 bg-brand-50/70'
              : 'border-slate-300 bg-white hover:border-brand-400 hover:bg-slate-50/60'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,application/pdf"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleUploadFile(file);
              e.target.value = '';
            }}
          />
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-brand-50 text-brand-600">
            {uploading ? (
              <Loader2 className="h-6 w-6 animate-spin" />
            ) : (
              <UploadCloud className="h-6 w-6" />
            )}
          </div>
          <p className="text-sm font-semibold text-slate-900">
            {uploading
              ? 'Procesando PDF e indexando embeddings…'
              : 'Arrastra un PDF aquí o haz clic para seleccionarlo'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Extracción página por página, fragmentación semántica e indexación híbrida (vector + léxico)
          </p>
        </div>

        {/* 1-click demo card */}
        <div className="flex flex-col justify-between rounded-xl border border-brand-200/80 bg-gradient-to-br from-brand-50 via-white to-slate-50 p-5 shadow-card dark:border-indigo-500/30 dark:from-indigo-950/80 dark:via-slate-900 dark:to-slate-900">
          <div>
            <div className="mb-2.5 inline-flex items-center gap-1.5 rounded-full bg-brand-100 px-2.5 py-0.5 text-[11px] font-semibold text-brand-700 dark:bg-indigo-500/20 dark:text-indigo-200">
              <Sparkles className="h-3 w-3" />
              Demo 1-clic (multi-documento)
            </div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Corporativo listo para probar
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Carga uno o ambos PDFs corporativos con sus Golden Datasets (6, 8 o 14 preguntas).
            </p>
          </div>
          <div className="mt-4 space-y-2">
            <button
              type="button"
              onClick={() => void handleLoadSample('all')}
              disabled={loadingSampleKey !== null}
              className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-brand-600 px-3 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loadingSampleKey === 'all' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Cargar ambos PDFs (multi-doc)
            </button>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => void handleLoadSample('architecture')}
                disabled={loadingSampleKey !== null}
                className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 transition hover:border-brand-300 hover:text-brand-700 disabled:opacity-60"
              >
                {loadingSampleKey === 'architecture' && <Loader2 className="h-3 w-3 animate-spin" />}
                AtlasPay v3.2
              </button>
              <button
                type="button"
                onClick={() => void handleLoadSample('convenio')}
                disabled={loadingSampleKey !== null}
                className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 transition hover:border-brand-300 hover:text-brand-700 disabled:opacity-60"
              >
                {loadingSampleKey === 'convenio' && <Loader2 className="h-3 w-3 animate-spin" />}
                Convenio 2026
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Documents table */}
      <div className="overflow-hidden rounded-xl border border-slate-200/80 bg-white shadow-card">
        <div className="flex items-center justify-between border-b border-slate-200/80 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">
            Documentos indexados ({documents.length})
          </h2>
          {loading && (
            <span className="inline-flex items-center gap-1.5 text-xs text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Actualizando…
            </span>
          )}
        </div>

        {documents.length === 0 && !loading ? (
          <div className="p-6">
            <EmptyState
              icon={<FileText className="h-6 w-6 text-slate-400" />}
              title="No hay documentos indexados"
              description="Sube tu primer archivo PDF o pulsa «Cargar demo (1 clic)» para empezar a consultar y evaluar modelos."
              className="border-0 py-8"
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200/80 bg-slate-50/70 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-5 py-3">Documento</th>
                  <th className="px-4 py-3">Estado</th>
                  <th className="px-4 py-3 text-right">Páginas</th>
                  <th className="px-4 py-3 text-right">Chunks</th>
                  <th className="px-4 py-3 text-right">Tamaño</th>
                  <th className="px-4 py-3">Hash</th>
                  <th className="px-4 py-3">Indexado</th>
                  <th className="px-5 py-3 text-right">Acciones</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {documents.map((doc) => {
                  const isConfirming = confirmDeleteId === doc.id;
                  const isDeleting = deletingId === doc.id;

                  return (
                    <tr key={doc.id} className="transition hover:bg-slate-50/70">
                      <td className="px-5 py-3.5">
                        <div className="flex items-center gap-2.5">
                          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-rose-50 text-rose-600 ring-1 ring-inset ring-rose-100">
                            <FileText className="h-4 w-4" />
                          </div>
                          <span className="max-w-[260px] truncate font-medium text-slate-900" title={doc.filename}>
                            {doc.filename}
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                          <CheckCircle2 className="h-3 w-3" />
                          {doc.status === 'indexed' || doc.status === 'ready'
                            ? 'Indexado'
                            : doc.status}
                        </span>
                      </td>
                      <td className="px-4 py-3.5 text-right font-medium text-slate-700 tabular-nums">
                        {formatNumber(doc.page_count)}
                      </td>
                      <td className="px-4 py-3.5 text-right font-medium text-slate-700 tabular-nums">
                        {formatNumber(doc.chunk_count)}
                      </td>
                      <td className="px-4 py-3.5 text-right text-slate-600 tabular-nums">
                        {formatBytes(doc.file_size_bytes)}
                      </td>
                      <td className="px-4 py-3.5">
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                          {doc.content_hash.slice(0, 10)}
                        </span>
                      </td>
                      <td className="px-4 py-3.5 text-xs text-slate-500 whitespace-nowrap">
                        {formatDateTime(doc.created_at)}
                      </td>
                      <td className="px-5 py-3.5">
                        <div className="flex items-center justify-end gap-2">
                          <button
                            type="button"
                            onClick={() => void handleInspectChunks(doc)}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-brand-300 hover:bg-brand-50 hover:text-brand-700"
                          >
                            <Eye className="h-3.5 w-3.5" />
                            Chunks
                          </button>

                          {['sample_architecture.pdf', 'convenio_tic_rrhh_2026.pdf'].includes(
                            doc.filename.toLowerCase()
                          ) ? (
                            <span
                              className="inline-flex items-center rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-500"
                              title="Documento corporativo base protegido en la demo pública"
                            >
                              Demo base
                            </span>
                          ) : isConfirming ? (
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => void handleDelete(doc)}
                                className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-rose-700 disabled:opacity-60"
                              >
                                {isDeleting && <Loader2 className="h-3 w-3 animate-spin" />}
                                Confirmar
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-600 hover:bg-slate-50"
                              >
                                No
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(doc.id)}
                              className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-400 transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600"
                              title="Eliminar documento"
                              aria-label={`Eliminar ${doc.filename}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Chunk Inspector Slide-over */}
      {inspectDoc && (
        <div className="fixed inset-0 z-50 flex justify-end">
          <div
            className="absolute inset-0 bg-slate-900/40 backdrop-blur-[1px]"
            onClick={() => setInspectDoc(null)}
            aria-hidden="true"
          />
          <div className="relative z-10 flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
            <div className="flex items-start justify-between gap-4 border-b border-slate-200 px-6 py-4">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-brand-600" />
                  <h3 className="truncate text-base font-semibold text-slate-900">
                    Inspector de chunks
                  </h3>
                </div>
                <p className="mt-0.5 truncate text-xs text-slate-500">
                  {inspectDoc.filename} · {inspectDoc.page_count} págs. · {inspectDoc.chunk_count} chunks
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspectDoc(null)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
                aria-label="Cerrar inspector"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {/* Filters */}
            <div className="flex flex-wrap items-center gap-2.5 border-b border-slate-200/80 bg-slate-50 px-6 py-3">
              <div className="relative flex-1">
                <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                <input
                  type="text"
                  value={chunkSearch}
                  onChange={(e) => setChunkSearch(e.target.value)}
                  placeholder="Buscar texto dentro de los chunks…"
                  className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pl-8 pr-3 text-xs text-slate-800 focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
                />
              </div>
              <select
                value={pageFilter}
                onChange={(e) => setPageFilter(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
              >
                <option value="all">Todas las páginas ({availablePages.length})</option>
                {availablePages.map((p) => (
                  <option key={p} value={String(p)}>
                    Página {p}
                  </option>
                ))}
              </select>
            </div>

            {/* Chunk list */}
            <div className="flex-1 space-y-3 overflow-y-auto px-6 py-4">
              {chunksLoading ? (
                <div className="flex flex-col items-center justify-center py-20 text-slate-500">
                  <Loader2 className="h-6 w-6 animate-spin text-brand-600" />
                  <p className="mt-2 text-xs">Cargando fragmentos indexados…</p>
                </div>
              ) : chunksError ? (
                <ErrorBanner message={chunksError} />
              ) : filteredChunks.length === 0 ? (
                <p className="py-12 text-center text-sm text-slate-500">
                  No se encontraron chunks que coincidan con el filtro.
                </p>
              ) : (
                filteredChunks.map((chunk) => (
                  <div
                    key={chunk.id}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="rounded-md bg-brand-50 px-2 py-0.5 text-[11px] font-semibold text-brand-700 ring-1 ring-inset ring-brand-200">
                          Página {chunk.page_number}
                        </span>
                        <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600 tabular-nums">
                          Chunk #{chunk.chunk_index}
                        </span>
                      </div>
                      <span className="text-[11px] font-medium text-slate-500 tabular-nums">
                        {formatNumber(chunk.token_count)} tokens
                      </span>
                    </div>
                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
                      {chunk.content}
                    </p>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function SummaryCard({
  label,
  value,
  icon,
  accent,
}: {
  label: string;
  value: string;
  icon: React.ReactNode;
  accent: string;
}) {
  return (
    <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-card">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        <div className={`flex h-8 w-8 items-center justify-center rounded-lg ${accent}`}>
          {icon}
        </div>
      </div>
      <div className="mt-2 text-2xl font-bold tracking-tight text-slate-900 tabular-nums">
        {value}
      </div>
    </div>
  );
}

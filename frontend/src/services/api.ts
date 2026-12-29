import type {
  BenchmarkRunDetail,
  BenchmarkRunRequest,
  BenchmarkRunsListResponse,
  ChatQueryRequest,
  ChatQueryResponse,
  ChunkPreview,
  DatasetPresetListResponse,
  DeleteResponse,
  DocumentResponse,
  DocumentsListResponse,
  HealthResponse,
  ModelsResponse,
  SampleDatasetResponse,
} from '../types/api';

const BASE_URL = '/api/v1';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  const fallback = `Error ${response.status}: ${response.statusText || 'Solicitud fallida'}`;
  try {
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      const data: unknown = await response.json();
      if (data && typeof data === 'object') {
        const record = data as Record<string, unknown>;
        if (typeof record.detail === 'string') return record.detail;
        if (Array.isArray(record.detail)) {
          return record.detail
            .map((item) => {
              if (item && typeof item === 'object' && 'msg' in item) {
                return String((item as { msg: unknown }).msg);
              }
              return JSON.stringify(item);
            })
            .join('; ');
        }
        if (typeof record.message === 'string') return record.message;
        if (typeof record.error === 'string') return record.error;
      }
      return fallback;
    }
    const text = await response.text();
    return text.trim() || fallback;
  } catch {
    return fallback;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, init);
  } catch {
    throw new ApiError(
      0,
      'No se pudo conectar con el servidor backend (/api/v1). Verifica que la API esté en ejecución.'
    );
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new ApiError(response.status, message);
  }

  return (await response.json()) as T;
}

export const api = {
  // Health
  getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>('/health');
  },

  // Documents
  uploadDocument(file: File): Promise<DocumentResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return request<DocumentResponse>('/documents/upload', {
      method: 'POST',
      body: formData,
    });
  },

  loadSampleDocument(sample: 'architecture' | 'convenio' = 'architecture'): Promise<DocumentResponse> {
    return request<DocumentResponse>(`/documents/load-sample?sample=${encodeURIComponent(sample)}`, {
      method: 'POST',
    });
  },

  loadAllSampleDocuments(): Promise<DocumentsListResponse> {
    return request<DocumentsListResponse>('/documents/load-samples', {
      method: 'POST',
    });
  },

  listDocuments(): Promise<DocumentsListResponse> {
    return request<DocumentsListResponse>('/documents');
  },

  getDocumentChunks(documentId: string): Promise<ChunkPreview[]> {
    return request<ChunkPreview[]>(`/documents/${encodeURIComponent(documentId)}/chunks`);
  },

  deleteDocument(documentId: string): Promise<DeleteResponse> {
    return request<DeleteResponse>(`/documents/${encodeURIComponent(documentId)}`, {
      method: 'DELETE',
    });
  },

  // Chat / RAG Copilot
  queryChat(payload: ChatQueryRequest): Promise<ChatQueryResponse> {
    return request<ChatQueryResponse>('/chat/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  // Benchmarks
  listModels(): Promise<ModelsResponse> {
    return request<ModelsResponse>('/benchmarks/models');
  },

  getDatasetPresets(): Promise<DatasetPresetListResponse> {
    return request<DatasetPresetListResponse>('/benchmarks/datasets');
  },

  getSampleDataset(preset: 'atlaspay' | 'convenio' | 'combined' = 'atlaspay'): Promise<SampleDatasetResponse> {
    return request<SampleDatasetResponse>(`/benchmarks/dataset/sample?preset=${encodeURIComponent(preset)}`);
  },

  runBenchmark(payload: BenchmarkRunRequest): Promise<BenchmarkRunDetail> {
    return request<BenchmarkRunDetail>('/benchmarks/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  listBenchmarks(): Promise<BenchmarkRunsListResponse> {
    return request<BenchmarkRunsListResponse>('/benchmarks');
  },

  getBenchmark(id: string): Promise<BenchmarkRunDetail> {
    return request<BenchmarkRunDetail>(`/benchmarks/${encodeURIComponent(id)}`);
  },

  deleteBenchmark(id: string): Promise<DeleteResponse> {
    return request<DeleteResponse>(`/benchmarks/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  async exportBenchmark(id: string, format: 'json' | 'csv', runName?: string): Promise<void> {
    let response: Response;
    try {
      response = await fetch(
        `${BASE_URL}/benchmarks/${encodeURIComponent(id)}/export?format=${format}`
      );
    } catch {
      throw new ApiError(0, 'No se pudo conectar con el servidor para exportar el benchmark.');
    }

    if (!response.ok) {
      const message = await parseErrorMessage(response);
      throw new ApiError(response.status, message);
    }

    const blob = await response.blob();
    const disposition = response.headers.get('content-disposition');
    let filename = '';
    if (disposition) {
      const match = disposition.match(/filename\*?=(?:UTF-8''|")?([^";\n]+)/i);
      if (match && match[1]) {
        filename = decodeURIComponent(match[1].replace(/"/g, ''));
      }
    }
    if (!filename) {
      const safeName = (runName || id)
        .toLowerCase()
        .replace(/[^a-z0-9-_]+/gi, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 48);
      filename = `benchmark-${safeName || id}.${format}`;
    }

    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  },
};

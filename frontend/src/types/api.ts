export type SearchMode = 'hybrid' | 'vector' | 'lexical';

export type ProviderType = 'mock' | 'ollama' | 'openai_compatible' | 'workers_ai';

export interface HealthResponse {
  status: 'ok' | 'degraded';
  app_name: string;
  version: string;
  database_dialect: string;
  database_connected: boolean;
  llm_provider: ProviderType;
  default_model: string;
  embedding_provider: ProviderType;
  embedding_model: string;
  active_real_models?: number;
}

export interface DocumentResponse {
  id: string;
  filename: string;
  page_count: number;
  chunk_count: number;
  file_size_bytes: number;
  content_hash: string;
  status: string;
  created_at: string;
}

export interface DocumentsListResponse {
  documents: DocumentResponse[];
  total: number;
}

export interface ChunkPreview {
  id: string;
  document_id: string;
  page_number: number;
  chunk_index: number;
  content: string;
  token_count: number;
  metadata?: Record<string, unknown>;
}

export interface DeleteResponse {
  deleted: boolean;
  id: string;
  message?: string;
}

export interface Citation {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  excerpt: string;
  valid: boolean;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  content: string;
  token_count: number;
  vector_score: number | null;
  lexical_score: number | null;
  rrf_score: number | null;
  score: number;
  citation_index: number;
}

export interface CitationCheck {
  valid_citations: number;
  invalid_citations: number;
  total_citations: number;
  has_citations: boolean;
  citation_precision: number;
  invalid_indices: number[];
}

export interface ChatQueryRequest {
  question: string;
  document_ids?: string[];
  search_mode: SearchMode;
  top_k: number;
  model_id?: string;
  provider?: string;
  temperature?: number;
}

export interface ChatQueryResponse {
  question: string;
  answer: string;
  model_id: string;
  provider: ProviderType;
  search_mode: SearchMode;
  citations: Citation[];
  citation_check: CitationCheck;
  retrieved_chunks: RetrievedChunk[];
  abstained: boolean;
  tokens_in: number;
  tokens_out: number;
  latency_ms: number;
  retrieval_latency_ms: number;
  cost_usd: number;
  projected_monthly_cost_10k_usd: number;
}

export interface ModelInfo {
  model_id: string;
  display_name: string;
  provider: ProviderType;
  input_price_per_1m: number;
  output_price_per_1m: number;
  is_local: boolean;
  description: string;
  context_window: number;
  available: boolean;
  required_env?: string | null;
  vendor?: string;
}

export interface ModelsResponse {
  models: ModelInfo[];
  default_model: string;
  judge_model: string;
  judge_provider: ProviderType;
  ollama_available?: boolean;
}

export interface DatasetPresetInfo {
  preset_id: string;
  name: string;
  label: string;
  description: string;
  total_items: number;
  document_filenames: string[];
}

export interface DatasetPresetListResponse {
  presets: DatasetPresetInfo[];
}

export interface GoldenItem {
  question_id: string;
  question: string;
  expected_answer: string;
  category: string;
  expected_pages: number[];
  is_unanswerable: boolean;
}

export interface SampleDatasetResponse {
  name: string;
  description: string;
  version: string;
  total_items: number;
  items: GoldenItem[];
}

export interface BenchmarkModelSelection {
  model_id: string;
  provider: ProviderType;
}

export interface BenchmarkRunRequest {
  name: string;
  models: BenchmarkModelSelection[];
  document_ids?: string[];
  search_mode: SearchMode;
  top_k: number;
  judge_model?: string;
  judge_provider?: string;
  dataset_name?: string;
  questions?: GoldenItem[];
  temperature?: number;
}

export interface ModelBenchmarkSummary {
  model_id: string;
  provider: ProviderType;
  total_questions: number;
  completed_questions: number;
  failed_questions: number;
  avg_faithfulness: number;
  avg_relevance: number;
  avg_correctness: number;
  avg_quality_score: number;
  hallucination_rate: number;
  citation_rate: number;
  avg_citation_precision: number;
  abstention_accuracy: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  avg_retrieval_latency_ms: number;
  total_tokens_in: number;
  total_tokens_out: number;
  total_cost_usd: number;
  avg_cost_per_query_usd: number;
  projected_monthly_cost_10k_usd: number;
  quality_per_dollar: number | null;
}

export interface BenchmarkResultItem {
  id: string;
  run_id: string;
  model_id: string;
  provider: ProviderType;
  question_id: string;
  question: string;
  expected_answer: string;
  category: string;
  is_unanswerable: boolean;
  answer: string;
  citations: Citation[];
  faithfulness: number;
  relevance: number;
  correctness: number;
  hallucination_detected: boolean;
  reasoning: string;
  valid_citations: number;
  invalid_citations: number;
  total_citations: number;
  has_citations: boolean;
  citation_precision: number;
  abstained: boolean;
  abstention_correct: boolean | null;
  tokens_in: number;
  tokens_out: number;
  latency_ms: number;
  retrieval_latency_ms: number;
  cost_usd: number;
  projected_monthly_cost_10k_usd: number;
  error: string | null;
  created_at: string;
}

export interface BenchmarkRunSummary {
  id: string;
  name: string;
  status: string;
  search_mode: SearchMode;
  top_k: number;
  judge_model: string;
  judge_provider: ProviderType;
  dataset_name: string;
  total_questions: number;
  total_models: number;
  duration_ms: number;
  config: Record<string, unknown>;
  created_at: string;
  completed_at: string | null;
  model_summaries: ModelBenchmarkSummary[];
}

export interface BenchmarkRunsListResponse {
  runs: BenchmarkRunSummary[];
  total: number;
}

export interface BenchmarkRunDetail extends BenchmarkRunSummary {
  results: BenchmarkResultItem[];
}

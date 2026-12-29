import {
  APP_NAME,
  APP_VERSION,
  CHUNK_OVERLAP,
  CHUNK_SIZE,
  CONVENIO_DOCUMENT,
  DATASET_PRESETS,
  EMBEDDING_DIM,
  GOLDEN_DATASET,
  MAX_UPLOAD_MB,
  MODEL_CATALOG,
  RRF_K,
  SAMPLE_DOCUMENT,
} from './sampleData.js';

const STOPWORDS = new Set([
  'de', 'la', 'el', 'los', 'las', 'en', 'y', 'o', 'a', 'que', 'por', 'para', 'con', 'sin', 'sobre',
  'del', 'al', 'un', 'una', 'unos', 'unas', 'es', 'son', 'se', 'su', 'sus', 'como', 'mas', 'pero',
  'esta', 'este', 'estos', 'estas', 'ese', 'esa', 'eso', 'cual', 'cuales', 'cuanto', 'cuantos',
  'que', 'donde', 'cuando', 'quien', 'fue', 'ser', 'estar', 'han', 'hay', 'entre', 'desde', 'hasta',
  'todo', 'toda', 'todos', 'todas', 'nos', 'les', 'muy', 'ya', 'si', 'no', 'the', 'and', 'or', 'of',
  'to', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
  'as', 'an', 'it', 'this', 'that', 'these', 'those', 'what', 'which', 'how', 'when', 'where',
]);

const ABSTENTION_PATTERNS = [
  'no encuentro informacion',
  'no dispongo de suficiente',
  'no se menciona en los documentos',
  'no consta en los documentos',
  'no hay evidencia suficiente',
  'no se encuentra en los documentos',
  'no tengo suficiente informacion',
  'no puedo responder con la informacion',
  'cannot find',
  'not mentioned in the provided context',
  'insufficient information',
  'not present in the provided',
  'i do not have enough information',
];

const CITATION_GROUP_RE = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
const FILE_PAGE_CITATION_RE = /[\[(]\s*([^\]\[\(\),\n]+\.pdf)\s*[,|]\s*(?:p[aá]gina|p[aá]g\.?|pag\.?|p\.?)\s*(\d{1,4})\s*[\])]/gi;

const PROTECTED_DEMO_FILENAMES = new Set([
  'sample_architecture.pdf',
  'convenio_tic_rrhh_2026.pdf',
]);

// Lightweight in-memory per-IP rate limiter for public demo protection.
const RATE_BUCKETS = new Map();
function checkRateLimit(request, bucketName, maxRequests, windowMs = 60_000) {
  const ip =
    request.headers.get('CF-Connecting-IP') ||
    request.headers.get('X-Forwarded-For')?.split(',')[0]?.trim() ||
    'global';
  const key = `${bucketName}:${ip}`;
  const now = Date.now();
  const prev = (RATE_BUCKETS.get(key) || []).filter((ts) => now - ts < windowMs);
  if (prev.length >= maxRequests) {
    return false;
  }
  prev.push(now);
  RATE_BUCKETS.set(key, prev);
  if (RATE_BUCKETS.size > 500) {
    for (const [k, v] of RATE_BUCKETS.entries()) {
      if (v.every((ts) => now - ts >= windowMs)) RATE_BUCKETS.delete(k);
    }
  }
  return true;
}

function getActiveRealModels(env) {
  const out = [];
  for (const m of Object.values(MODEL_CATALOG)) {
    if (m.provider === 'workers_ai' && env.AI && typeof env.AI.run === 'function') {
      out.push(m);
    } else if (m.provider === 'openai_compatible') {
      const creds = resolveVendorCredentials(env, m.model_id);
      if (creds.apiKey) out.push(m);
    }
  }
  return out;
}

function getDefaultRealOrMockModel(env) {
  const priority = [
    '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
    'qwen/qwen3.8-27b',
    'gemini-3.5-flash-lite',
    'openai/gpt-oss-120b',
    '@cf/meta/llama-3.1-8b-instruct-fast',
  ];
  const active = getActiveRealModels(env);
  for (const id of priority) {
    const match = active.find((m) => m.model_id === id);
    if (match) return { model_id: match.model_id, provider: match.provider };
  }
  if (active.length > 0) return { model_id: active[0].model_id, provider: active[0].provider };
  return { model_id: 'mock-rag-pro', provider: 'mock' };
}

const OPEN_ENDED_PATTERNS = [
  'resume', 'resumen', 'resumir', 'sintetiza', 'puntos clave', 'objetivos principales',
  'vision general', 'metricas', 'cifras', 'fechas', 'importes', 'valores', 'riesgos',
  'limitaciones', 'requisitos', 'cumplimiento', 'normativa', 'obligaciones', 'politicas',
  'conclusiones', 'hallazgos', 'que incluye', 'que establece', 'que describe', 'explica',
  'describe', 'enumera', 'lista', 'summary', 'summarize', 'key points', 'overview',
  'metrics', 'figures', 'dates', 'risks', 'limitations', 'requirements', 'compliance',
];
const METRICS_INTENT = new Set(['metricas', 'cifras', 'fechas', 'numeros', 'valores', 'importes', 'porcentaje', 'plazo', 'sla']);
const RISK_INTENT = new Set(['riesgos', 'limitaciones', 'requisitos', 'cumplimiento', 'seguridad', 'normativa', 'cifrado', 'certificaciones', 'prohibido', 'incidente', 'auditoria', 'dpa']);
const GENERIC_QUERY_TOKENS = new Set([
  'documento', 'documentos', 'archivo', 'archivos', 'texto', 'informacion', 'mencionadas',
  'mencionados', 'relevantes', 'principales', 'clave', 'general', 'generales', 'indica',
  'explica', 'resume', 'resumen', 'describe', 'describen', 'corresponden', 'corresponde',
  'establece', 'incluye', 'dice', 'cual', 'cuales', 'cuanto', 'cuantos', 'fecha', 'prevista',
  'datos', 'puntos', 'objetivos', 'segun', 'lenguajes', 'lenguaje', 'escritos', 'escrito',
  'componen', 'compone', 'uno', 'dos', 'tres', 'cuatro',
]);

function foldText(text) {
  return (text || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

function tokenize(text) {
  return foldText(text)
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length >= 2 && !STOPWORDS.has(t));
}

function stemToken(token) {
  if (token.length <= 4) return token;
  return token.replace(/(aciones|icion|amientos|imiento|idades|mente|cion|sion|idad|ando|iendo|ados|idas|aros|eros|es|os|as|ar|er|ir|s)$/, '') || token;
}

function estimateTokens(text) {
  return Math.max(1, Math.ceil((text || '').length / 4));
}

function round(val, digits = 6) {
  const f = 10 ** digits;
  return Math.round(val * f) / f;
}

function stableHashInt(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

async function sha256Hex(input) {
  const data = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  const digest = await crypto.subtle.digest('SHA-256', data);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function computeEmbedding(text, dim = EMBEDDING_DIM) {
  const vec = new Float64Array(dim);
  const tokens = tokenize(text);
  if (tokens.length === 0) return Array.from(vec);

  const counts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    const isNumeric = /\d/.test(t);
    const w = isNumeric ? 1.8 : 1.0;
    counts.set(`u:${t}`, (counts.get(`u:${t}`) || 0) + w);
    const st = stemToken(t);
    counts.set(`s:${st}`, (counts.get(`s:${st}`) || 0) + w * 0.7);
    if (i + 1 < tokens.length) {
      counts.set(`b:${t}_${tokens[i + 1]}`, (counts.get(`b:${t}_${tokens[i + 1]}`) || 0) + 0.8);
    }
  }

  for (const [feat, tf] of counts.entries()) {
    const h = stableHashInt(feat);
    const h2 = stableHashInt(`sign:${feat}`);
    const idx = h % dim;
    const sign = (h2 & 1) === 0 ? 1 : -1;
    vec[idx] += sign * (1 + Math.log(tf));
  }

  let norm = 0;
  for (let i = 0; i < dim; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm);
  if (norm > 0) {
    for (let i = 0; i < dim; i++) vec[i] = Math.round((vec[i] / norm) * 1e6) / 1e6;
  }
  return Array.from(vec);
}

function cosineSimilarity(a, b) {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

function computePricing(modelId, tokensIn, tokensOut) {
  const entry = MODEL_CATALOG[modelId];
  if (!entry) return { costUsd: 0, projected10k: 0 };
  const costUsd = Math.max(
    0,
    (Math.max(0, tokensIn) / 1_000_000) * entry.input_price_per_1m +
      (Math.max(0, tokensOut) / 1_000_000) * entry.output_price_per_1m
  );
  return {
    costUsd: round(costUsd, 8),
    projected10k: round(costUsd * 10_000, 4),
  };
}

function computePercentile(values, percentile) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0];
  const rank = (percentile / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const weight = rank - lo;
  return sorted[lo] * (1 - weight) + sorted[hi] * weight;
}

function chunkPageText(text, chunkSize = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const clean = (text || '').replace(/\r\n/g, '\n').replace(/[ \t\f\v]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
  if (!clean) return [];
  if (clean.length <= chunkSize) return [clean];

  const paragraphs = clean.split(/\n\n+/).map((p) => p.trim()).filter(Boolean);
  const chunks = [];
  let current = '';

  for (const para of paragraphs) {
    if (!current) {
      current = para;
    } else if (current.length + 2 + para.length <= chunkSize) {
      current = `${current}\n\n${para}`;
    } else {
      chunks.push(current);
      const tail = overlap > 0 ? current.slice(-overlap).trim() : '';
      current = tail ? `${tail}\n\n${para}` : para;
      while (current.length > chunkSize) {
        const splitAt = current.lastIndexOf(' ', chunkSize);
        const cut = splitAt > chunkSize * 0.5 ? splitAt : chunkSize;
        chunks.push(current.slice(0, cut).trim());
        const nextStart = Math.max(0, cut - overlap);
        current = current.slice(nextStart).trim();
      }
    }
  }
  if (current) chunks.push(current);
  return chunks.filter(Boolean);
}

function detectAbstention(answer) {
  const folded = foldText(answer);
  return ABSTENTION_PATTERNS.some((p) => folded.includes(p));
}

function extractCitations(answer, retrievedChunks) {
  const byIdx = new Map();
  const byFilePage = new Map();
  for (const c of retrievedChunks) {
    byIdx.set(c.citation_index, c);
    const key = `${c.filename.toLowerCase()}::${c.page_number}`;
    if (!byFilePage.has(key)) byFilePage.set(key, c);
  }

  const validSeen = new Set();
  const invalidSeen = new Set();
  const citations = [];

  const pushValid = (chunk) => {
    if (validSeen.has(chunk.citation_index)) return;
    validSeen.add(chunk.citation_index);
    const snippet = chunk.content.length > 220 ? `${chunk.content.slice(0, 217).trim()}...` : chunk.content;
    citations.push({
      index: chunk.citation_index,
      chunk_id: chunk.chunk_id,
      document_id: chunk.document_id,
      filename: chunk.filename,
      page_number: chunk.page_number,
      excerpt: snippet,
      valid: true,
    });
  };

  FILE_PAGE_CITATION_RE.lastIndex = 0;
  let fm;
  while ((fm = FILE_PAGE_CITATION_RE.exec(answer || '')) !== null) {
    const key = `${fm[1].trim().toLowerCase()}::${Number.parseInt(fm[2], 10)}`;
    if (byFilePage.has(key)) {
      pushValid(byFilePage.get(key));
    } else {
      invalidSeen.add(Number.parseInt(fm[2], 10) || 0);
    }
  }

  CITATION_GROUP_RE.lastIndex = 0;
  let match;
  while ((match = CITATION_GROUP_RE.exec(answer || '')) !== null) {
    const nums = match[1].split(',').map((s) => Number.parseInt(s.trim(), 10));
    for (const num of nums) {
      if (!Number.isFinite(num)) continue;
      if (byIdx.has(num)) {
        pushValid(byIdx.get(num));
      } else {
        invalidSeen.add(num);
      }
    }
  }

  citations.sort((a, b) => a.index - b.index);
  const validCount = validSeen.size;
  const invalidCount = invalidSeen.size;
  const totalCount = validCount + invalidCount;
  const precision = totalCount > 0 ? validCount / totalCount : 0;

  return {
    citations,
    check: {
      valid_citations: validCount,
      invalid_citations: invalidCount,
      total_citations: totalCount,
      has_citations: validCount > 0,
      citation_precision: round(precision, 4),
      invalid_indices: [...invalidSeen].sort((a, b) => a - b),
    },
  };
}

function buildFtsQuery(text) {
  const tokens = tokenize(text).slice(0, 12);
  if (tokens.length === 0) return null;
  return tokens.map((t) => `"${t.replace(/"/g, '')}"`).join(' OR ');
}

function reciprocalRankFusion(vectorRows, lexicalRows, k = RRF_K, topK = 5) {
  const combined = new Map();
  vectorRows.forEach((row, i) => {
    const rank = i + 1;
    const entry = combined.get(row.id) || { row, vector_score: null, lexical_score: null, rrf_score: 0 };
    entry.vector_score = round(row.vector_score, 4);
    entry.rrf_score += 1 / (k + rank);
    combined.set(row.id, entry);
  });
  lexicalRows.forEach((row, i) => {
    const rank = i + 1;
    const entry = combined.get(row.id) || { row, vector_score: null, lexical_score: null, rrf_score: 0 };
    entry.lexical_score = round(row.lexical_score, 4);
    entry.rrf_score += 1 / (k + rank);
    combined.set(row.id, entry);
  });
  return [...combined.values()]
    .sort((a, b) => b.rrf_score - a.rrf_score)
    .slice(0, topK)
    .map((e) => ({
      ...e.row,
      vector_score: e.vector_score,
      lexical_score: e.lexical_score,
      rrf_score: round(e.rrf_score, 5),
      score: round(e.rrf_score, 5),
    }));
}

async function retrieveChunks(db, query, searchMode = 'hybrid', topK = 5, documentIds = null) {
  const started = performance.now();
  const qVec = computeEmbedding(query);

  const hasFilter = Array.isArray(documentIds) && documentIds.length > 0;
  const placeholders = hasFilter ? documentIds.map(() => '?').join(',') : '';
  const docParams = hasFilter ? [...documentIds] : [];

  const allRes = await db
    .prepare(
      `SELECT c.id, c.document_id, d.filename, c.page_number, c.chunk_index, c.content, c.token_count, c.embedding_json
       FROM document_chunks c
       JOIN documents d ON d.id = c.document_id
       ${hasFilter ? `WHERE c.document_id IN (${placeholders})` : ''}`
    )
    .bind(...docParams)
    .all();

  const rows = allRes.results || [];
  if (rows.length === 0) {
    return { chunks: [], latencyMs: round(performance.now() - started, 2) };
  }

  const candidateLimit = Math.min(rows.length, Math.max(topK * 3, 15));

  // Vector scoring (exact cosine over normalized 384-dim embeddings stored in D1)
  const vectorRanked = rows
    .map((r) => {
      const emb = JSON.parse(r.embedding_json);
      return { ...r, vector_score: cosineSimilarity(qVec, emb) };
    })
    .sort((a, b) => b.vector_score - a.vector_score)
    .slice(0, candidateLimit);

  // Real SQLite FTS5 BM25 lexical search inside Cloudflare D1!
  let lexicalRanked = [];
  if (searchMode === 'hybrid' || searchMode === 'lexical') {
    const ftsQuery = buildFtsQuery(query);
    if (ftsQuery) {
      const ftsRes = await db
        .prepare(
          `SELECT c.id, c.document_id, d.filename, c.page_number, c.chunk_index, c.content, c.token_count,
                  -bm25(document_chunks_fts) AS lexical_score
           FROM document_chunks_fts
           JOIN document_chunks c ON c.id = document_chunks_fts.chunk_id
           JOIN documents d ON d.id = c.document_id
           WHERE document_chunks_fts MATCH ?
           ${hasFilter ? `AND c.document_id IN (${placeholders})` : ''}
           ORDER BY bm25(document_chunks_fts)
           LIMIT ?`
        )
        .bind(ftsQuery, ...docParams, candidateLimit)
        .all();
      lexicalRanked = (ftsRes.results || []).map((r) => ({
        ...r,
        lexical_score: Math.max(0, Number(r.lexical_score) || 0),
      }));
    }
  }

  let selected;
  if (searchMode === 'vector') {
    selected = vectorRanked.slice(0, topK).map((r) => ({
      ...r,
      vector_score: round(r.vector_score, 4),
      lexical_score: null,
      rrf_score: null,
      score: round(r.vector_score, 4),
    }));
  } else if (searchMode === 'lexical') {
    selected = lexicalRanked.slice(0, topK).map((r) => ({
      ...r,
      vector_score: null,
      lexical_score: round(r.lexical_score, 4),
      rrf_score: null,
      score: round(r.lexical_score, 4),
    }));
  } else {
    selected = reciprocalRankFusion(vectorRanked, lexicalRanked, RRF_K, topK);
  }

  const retrieved = selected.map((r, idx) => ({
    chunk_id: r.id,
    document_id: r.document_id,
    filename: r.filename,
    page_number: r.page_number,
    chunk_index: r.chunk_index,
    content: r.content,
    token_count: r.token_count,
    vector_score: r.vector_score,
    lexical_score: r.lexical_score,
    rrf_score: r.rrf_score,
    score: r.score,
    citation_index: idx + 1,
  }));

  return { chunks: retrieved, latencyMs: round(performance.now() - started, 2) };
}

function splitSentences(text) {
  const masked = (text || '')
    .replace(/\r\n/g, '\n')
    .replace(/\b(Art|Arts|pág|pag|p|pp|ej|Dr|Dra|Sr|Sra|etc|núm|num|N\.º)\./gi, '$1<DOT>')
    .replace(/\b(S)\.(L)\./gi, '$1<DOT>$2<DOT>')
    .replace(/(\d+)\.(º|ª)/g, '$1<DOT>$2')
    .replace(/(\d+)\.(\d+)/g, '$1<DOT>$2')
    .replace(/(v\d+)\.(\d+)/gi, '$1<DOT>$2');
  return masked
    .split(/(?<=[.!?])\s+|\n{2,}|\n(?=[A-ZÁÉÍÓÚÑ•])/)
    .map((s) =>
      s
        .replace(/<DOT>/g, '.')
        .replace(/\n+/g, ' ')
        .replace(/\s{2,}/g, ' ')
        .trim()
    )
    .filter((s) => s.length >= 22 && !/^\d+[\-–—]\d+\)/.test(s) && !/^Página \d+ de \d+/i.test(s))
    .map((s) =>
      s
        .replace(/^Art\.\s*\d+(?:[–\-]\d+)?\s*[—\-:]\s*/, '')
        .replace(/^\d+(?:[–\-]\d+)?\s*[).—\-]\s*/, '')
        .trim()
    )
    .filter((s) => s.length >= 20);
}

function tokenCoverage(questionTokens, textTokensSet, textStemsSet) {
  if (questionTokens.size === 0) return 0;
  let score = 0;
  const unmatched = [];
  for (const t of questionTokens) {
    if (textTokensSet.has(t)) {
      score += 1;
    } else {
      unmatched.push(t);
    }
  }
  for (const t of unmatched) {
    if (textStemsSet.has(stemToken(t))) score += 0.5;
  }
  return score / questionTokens.size;
}

function synthesizeMockAnswer(question, retrievedChunks, modelId) {
  const qFolded = foldText(question);
  const openEnded = OPEN_ENDED_PATTERNS.some((p) => qFolded.includes(p));
  const qAll = tokenize(question);
  const qSpecific = qAll.filter((t) => !GENERIC_QUERY_TOKENS.has(t));
  const qTokens = new Set(qSpecific.length > 0 ? qSpecific : qAll);
  const wantsMetrics = qAll.some((t) => METRICS_INTENT.has(t));
  const wantsRisks = qAll.some((t) => RISK_INTENT.has(t));

  const jitter = (stableHashInt(`${modelId}:${question}`) % 70) - 20;
  let baseLatency = 420;
  if (modelId.includes('fast')) baseLatency = 165;
  else if (modelId.includes('local')) baseLatency = 680;
  const latencyMs = round(Math.max(85, baseLatency + jitter), 1);

  const contextText = retrievedChunks.map((c) => c.content).join('\n');
  const ctxTokens = new Set(tokenize(contextText));
  const ctxStems = new Set([...ctxTokens].map(stemToken));
  const exactCtxHits = [...qTokens].filter((t) => ctxTokens.has(t));
  const missingCompletely = [...qTokens].filter((t) => !ctxTokens.has(t) && !ctxStems.has(stemToken(t)));
  const missingRatio = qTokens.size > 0 ? missingCompletely.length / qTokens.size : 0;
  const coverage = tokenCoverage(qTokens, ctxTokens, ctxStems);
  const tokensIn = estimateTokens(question) + estimateTokens(contextText) + 110;

  if (
    retrievedChunks.length === 0 ||
    (!openEnded && (
      exactCtxHits.length === 0 ||
      coverage < 0.36 ||
      (qTokens.size <= 7 && missingCompletely.length >= 2 && missingRatio >= 0.35) ||
      (missingCompletely.length >= 3 && missingRatio >= 0.40)
    ))
  ) {
    const answer =
      'No encuentro información suficiente en los documentos proporcionados para responder con precisión a esta pregunta sin especular.';
    return {
      text: answer,
      tokens_in: tokensIn,
      tokens_out: estimateTokens(answer),
      latency_ms: latencyMs,
    };
  }

  const scored = [];
  for (const chunk of retrievedChunks) {
    for (const sentence of splitSentences(chunk.content)) {
      const sTokens = new Set(tokenize(sentence));
      const sStems = new Set([...sTokens].map(stemToken));
      const cov = tokenCoverage(qTokens, sTokens, sStems);
      let intentBonus = 0;
      if (wantsMetrics && (/\d/.test(sentence) || sentence.includes('%') || sTokens.has('eur'))) intentBonus += 0.35;
      if (wantsRisks && [...sTokens].some((t) => RISK_INTENT.has(t))) intentBonus += 0.35;
      if (openEnded && sentence.length >= 40) intentBonus += 0.12;
      const numericBonus = /\d/.test(sentence) ? 0.08 : 0;
      const rankBonus = 0.06 / Math.max(1, chunk.citation_index);
      scored.push({
        sentence,
        chunk,
        score: cov + intentBonus + numericBonus + rankBonus,
      });
    }
  }
  scored.sort((a, b) => b.score - a.score);

  const maxItems = modelId.includes('fast') ? 1 : modelId.includes('local') ? 2 : 3;
  const chosen = [];
  const usedChunkIds = new Set();
  const seenKeys = new Set();

  for (const item of scored) {
    if (usedChunkIds.has(item.chunk.chunk_id)) continue;
    const key = item.sentence.toLowerCase().slice(0, 60);
    if (seenKeys.has(key)) continue;
    seenKeys.add(key);
    usedChunkIds.add(item.chunk.chunk_id);
    chosen.push(item);
    if (chosen.length >= maxItems) break;
  }
  if (chosen.length < maxItems) {
    for (const item of scored) {
      const key = item.sentence.toLowerCase().slice(0, 60);
      if (seenKeys.has(key)) continue;
      seenKeys.add(key);
      chosen.push(item);
      if (chosen.length >= maxItems) break;
    }
  }

  const formatted = chosen.map(
    (s) => `${s.sentence.replace(/[.\s]+$/, '')} [${s.chunk.filename}, pág. ${s.chunk.page_number}].`
  );

  let answer;
  if (openEnded) {
    const lead = wantsMetrics
      ? 'Principales métricas, cifras y fechas identificadas en los documentos:'
      : wantsRisks
        ? 'Riesgos, controles y requisitos de cumplimiento identificados:'
        : 'Resumen de los puntos clave encontrados en los documentos:';
    answer = `${lead}\n${formatted.map((f) => `• ${f}`).join('\n')}`;
  } else {
    answer = formatted.join(' ');
  }

  return {
    text: answer,
    tokens_in: tokensIn,
    tokens_out: estimateTokens(answer),
    latency_ms: latencyMs,
  };
}

function resolveVendorCredentials(env, modelId) {
  const lower = (modelId || '').toLowerCase();
  if (lower.startsWith('gemini-')) {
    return {
      apiBase: env.GEMINI_API_BASE || 'https://generativelanguage.googleapis.com/v1beta/openai',
      apiKey: (env.GEMINI_API_KEY || '').trim(),
      requiredEnv: 'GEMINI_API_KEY',
    };
  }
  if (
    lower.startsWith('openai/gpt-oss-') ||
    lower.startsWith('qwen/qwen3') ||
    lower.startsWith('llama-3.1-8b-instant') ||
    lower.includes('70b-versatile')
  ) {
    return {
      apiBase: env.GROQ_API_BASE || 'https://api.groq.com/openai/v1',
      apiKey: (env.GROQ_API_KEY || '').trim(),
      requiredEnv: 'GROQ_API_KEY',
    };
  }
  return {
    apiBase: env.OPENAI_API_BASE || 'https://api.openai.com/v1',
    apiKey: (env.OPENAI_API_KEY || '').trim(),
    requiredEnv: 'OPENAI_API_KEY',
  };
}

class ProviderUnavailableError extends Error {
  constructor(message, status = 400) {
    super(message);
    this.status = status;
  }
}

function assertProviderAvailable(env, provider, modelId) {
  if (provider === 'mock') return;
  if (provider === 'workers_ai') {
    if (!env.AI || typeof env.AI.run !== 'function') {
      throw new ProviderUnavailableError(
        `El binding nativo AI (Cloudflare Workers AI) no está configurado para '${modelId}'.`,
        503
      );
    }
    return;
  }
  if (provider === 'ollama') {
    throw new ProviderUnavailableError(
      `Ollama no está disponible desde el edge de Cloudflare para el modelo '${modelId}'. Ejecútalo en local con Docker Compose (OLLAMA_BASE_URL) o selecciona un modelo Mock/API.`,
      503
    );
  }
  if (provider === 'openai_compatible') {
    const creds = resolveVendorCredentials(env, modelId);
    if (!creds.apiKey) {
      throw new ProviderUnavailableError(
        `El modelo real '${modelId}' requiere el secret ${creds.requiredEnv} configurado en Cloudflare Workers (npx wrangler secret put ${creds.requiredEnv}). No se realiza fallback silencioso a Mock.`,
        400
      );
    }
    return;
  }
  throw new ProviderUnavailableError(`Proveedor LLM no soportado: '${provider}'.`, 400);
}

async function generateAnswer(env, modelId, provider, question, retrievedChunks) {
  assertProviderAvailable(env, provider, modelId);
  if (provider === 'workers_ai') {
    const started = performance.now();
    const contextBlock = retrievedChunks
      .map((c) => `[${c.citation_index}] (${c.filename}, pág. ${c.page_number}): ${c.content}`)
      .join('\n\n');
    const systemPrompt =
      'Eres un copiloto documental estricto. Responde en español usando únicamente el contexto proporcionado y cita cada afirmación con el nombre exacto del archivo y la página.\nEjemplo de cita válida: El SLA del plan Enterprise es del 99.95% [sample_architecture.pdf, pág. 2].\nSi la información no está en el contexto, responde exactamente: "No encuentro información suficiente en los documentos proporcionados".';
    const userPrompt = `CONTEXTO:\n${contextBlock}\n\nPREGUNTA:\n${question}`;
    const result = await env.AI.run(modelId, {
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPrompt },
      ],
      temperature: 0.1,
      max_tokens: 768,
    });
    const text =
      (typeof result?.response === 'string' && result.response) ||
      result?.choices?.[0]?.message?.content ||
      '';
    const tokensIn =
      result?.usage?.prompt_tokens ?? estimateTokens(systemPrompt + userPrompt);
    const tokensOut = result?.usage?.completion_tokens ?? estimateTokens(text);
    return {
      text: text.trim(),
      tokens_in: tokensIn,
      tokens_out: tokensOut,
      latency_ms: round(performance.now() - started, 1),
    };
  }
  if (provider === 'openai_compatible') {
    const creds = resolveVendorCredentials(env, modelId);
    const started = performance.now();
    const baseUrl = creds.apiBase.replace(/\/+$/, '');
    const contextBlock = retrievedChunks
      .map((c) => `[${c.citation_index}] (${c.filename}, pág. ${c.page_number}): ${c.content}`)
      .join('\n\n');
    const systemPrompt =
      'Eres un copiloto documental estricto. Responde en español usando únicamente el contexto proporcionado y cita cada afirmación con el nombre exacto del archivo y la página.\nEjemplo de cita válida: El SLA del plan Enterprise es del 99.95% [sample_architecture.pdf, pág. 2].\nSi la información no está en el contexto, responde exactamente: "No encuentro información suficiente en los documentos proporcionados".';
    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${creds.apiKey}`,
      },
      body: JSON.stringify({
        model: modelId,
        temperature: 0.1,
        max_tokens: 768,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: `CONTEXTO:\n${contextBlock}\n\nPREGUNTA:\n${question}` },
        ],
      }),
    });
    if (!res.ok) {
      throw new Error(`OpenAI-compatible provider HTTP ${res.status}`);
    }
    const data = await res.json();
    const text = data.choices?.[0]?.message?.content || '';
    const tokensIn = data.usage?.prompt_tokens ?? estimateTokens(contextBlock + question);
    const tokensOut = data.usage?.completion_tokens ?? estimateTokens(text);
    return {
      text,
      tokens_in: tokensIn,
      tokens_out: tokensOut,
      latency_ms: round(performance.now() - started, 1),
    };
  }
  return synthesizeMockAnswer(question, retrievedChunks, modelId);
}

function evaluateWithMockJudge(item, answer, citationCheck, abstained, retrievedChunks) {
  const ctxText = retrievedChunks.map((c) => c.content).join(' ');
  const expTokens = new Set(tokenize(item.expected_answer));
  const ansTokens = new Set(tokenize(answer));
  const ansStems = new Set([...ansTokens].map(stemToken));
  const ctxTokens = new Set(tokenize(ctxText));
  const ctxStems = new Set([...ctxTokens].map(stemToken));

  if (item.is_unanswerable) {
    if (abstained) {
      return {
        faithfulness: 1.0,
        relevance: 0.96,
        correctness: 1.0,
        hallucination_detected: false,
        reasoning:
          'El modelo identificó correctamente que la pregunta no está soportada por el documento y se abstuvo sin inventar hechos.',
      };
    }
    return {
      faithfulness: 0.15,
      relevance: 0.4,
      correctness: 0.0,
      hallucination_detected: true,
      reasoning:
        'Alucinación detectada: la pregunta no tiene respuesta en el documento, pero el modelo emitió afirmaciones en lugar de abstenerse.',
    };
  }

  if (!item.is_unanswerable && abstained) {
    return {
      faithfulness: 0.85,
      relevance: 0.3,
      correctness: 0.15,
      hallucination_detected: false,
      reasoning:
        'El modelo se abstuvo innecesariamente pese a existir evidencia en los chunks recuperados.',
    };
  }

  const expectedOverlap = tokenCoverage(expTokens, ansTokens, ansStems);
  const groundedOverlap = tokenCoverage(ansTokens, ctxTokens, ctxStems);
  const citBoost = citationCheck.has_citations && citationCheck.invalid_citations === 0 ? 0.08 : -0.1;

  const faithfulness = Math.min(1, Math.max(0, groundedOverlap * 0.95 + citBoost + (abstained ? -0.35 : 0.05)));
  const correctness = Math.min(1, Math.max(0, expectedOverlap * 1.15 + (abstained ? -0.4 : 0.1)));
  const relevance = Math.min(1, Math.max(0, 0.55 + expectedOverlap * 0.45 + (citationCheck.has_citations ? 0.05 : -0.05)));
  const hallucination = faithfulness < 0.6 || citationCheck.invalid_citations > 0;

  return {
    faithfulness: round(faithfulness, 3),
    relevance: round(relevance, 3),
    correctness: round(correctness, 3),
    hallucination_detected: hallucination,
    reasoning: hallucination
      ? 'Se detectaron afirmaciones con bajo soporte en los chunks recuperados o índices de cita inválidos.'
      : `Respuesta fiel al contexto (${citationCheck.valid_citations} citas válidas verificadas, cobertura esperada ${(expectedOverlap * 100).toFixed(0)}%).`,
  };
}

function aggregateSummaries(results) {
  const groups = new Map();
  for (const r of results) {
    const key = `${r.provider}::${r.model_id}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }

  const summaries = [];
  for (const items of groups.values()) {
    const first = items[0];
    const completed = items.filter((r) => !r.error);
    const failed = items.length - completed.length;
    const denom = Math.max(1, completed.length);

    const avgFaith = completed.reduce((s, r) => s + r.faithfulness, 0) / denom;
    const avgRel = completed.reduce((s, r) => s + r.relevance, 0) / denom;
    const avgCorr = completed.reduce((s, r) => s + r.correctness, 0) / denom;
    const avgQual = (avgFaith + avgRel + avgCorr) / 3;
    const hallRate = completed.filter((r) => r.hallucination_detected).length / denom;
    const citRate = completed.filter((r) => r.has_citations).length / denom;
    // Exclude correctly abstained unanswerable questions with zero citations from precision.
    const citationEligible = completed.filter(
      (r) => !(r.is_unanswerable && r.abstained && !r.has_citations)
    );
    const avgCitPrec =
      citationEligible.length > 0
        ? citationEligible.reduce((s, r) => s + r.citation_precision, 0) / citationEligible.length
        : 0;

    const unanswerableRows = completed.filter((r) => r.is_unanswerable);
    const abstAcc =
      unanswerableRows.length > 0
        ? unanswerableRows.filter((r) => r.abstained).length / unanswerableRows.length
        : 1.0;

    const latencies = completed.map((r) => r.latency_ms);
    const avgLat = latencies.reduce((s, v) => s + v, 0) / denom;
    const p95Lat = computePercentile(latencies, 95);
    const avgRetLat = completed.reduce((s, r) => s + r.retrieval_latency_ms, 0) / denom;

    const totalIn = completed.reduce((s, r) => s + r.tokens_in, 0);
    const totalOut = completed.reduce((s, r) => s + r.tokens_out, 0);
    const totalCost = completed.reduce((s, r) => s + r.cost_usd, 0);
    const avgCost = totalCost / denom;
    const proj10k = avgCost * 10_000;
    const qualPerDollar = proj10k > 0 ? round(avgQual / proj10k, 4) : null;

    summaries.push({
      model_id: first.model_id,
      provider: first.provider,
      total_questions: items.length,
      completed_questions: completed.length,
      failed_questions: failed,
      avg_faithfulness: round(avgFaith, 4),
      avg_relevance: round(avgRel, 4),
      avg_correctness: round(avgCorr, 4),
      avg_quality_score: round(avgQual, 4),
      hallucination_rate: round(hallRate, 4),
      citation_rate: round(citRate, 4),
      avg_citation_precision: round(avgCitPrec, 4),
      abstention_accuracy: round(abstAcc, 4),
      avg_latency_ms: round(avgLat, 2),
      p95_latency_ms: round(p95Lat, 2),
      avg_retrieval_latency_ms: round(avgRetLat, 2),
      total_tokens_in: totalIn,
      total_tokens_out: totalOut,
      total_cost_usd: round(totalCost, 8),
      avg_cost_per_query_usd: round(avgCost, 8),
      projected_monthly_cost_10k_usd: round(proj10k, 4),
      quality_per_dollar: qualPerDollar,
    });
  }

  return summaries.sort((a, b) => b.avg_quality_score - a.avg_quality_score);
}

async function indexDocumentPages(db, filename, fileSizeBytes, contentHash, pages) {
  const existing = await db
    .prepare('SELECT id, filename, page_count, chunk_count, file_size_bytes, content_hash, status, created_at FROM documents WHERE content_hash = ?')
    .bind(contentHash)
    .first();
  if (existing) return { doc: existing, duplicate: true };

  const docId = crypto.randomUUID();
  const now = new Date().toISOString();
  const chunkInserts = [];
  let globalChunkIdx = 0;

  for (const page of pages) {
    const pieces = chunkPageText(page.text);
    for (const content of pieces) {
      const chunkId = crypto.randomUUID();
      const emb = computeEmbedding(content);
      const tokenCount = estimateTokens(content);
      chunkInserts.push({
        chunkId,
        pageNumber: page.page_number,
        chunkIndex: globalChunkIdx++,
        content,
        tokenCount,
        metadata: JSON.stringify({ filename, page_number: page.page_number }),
        embedding: JSON.stringify(emb),
      });
    }
  }

  if (chunkInserts.length === 0) {
    throw new Error('No se pudo extraer texto indexable del documento.');
  }

  const stmts = [
    db
      .prepare(
        'INSERT INTO documents (id, filename, page_count, chunk_count, file_size_bytes, content_hash, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)'
      )
      .bind(docId, filename, pages.length, chunkInserts.length, fileSizeBytes, contentHash, 'indexed', now),
  ];

  for (const c of chunkInserts) {
    stmts.push(
      db
        .prepare(
          'INSERT INTO document_chunks (id, document_id, page_number, chunk_index, content, token_count, metadata_json, embedding_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)'
        )
        .bind(c.chunkId, docId, c.pageNumber, c.chunkIndex, c.content, c.tokenCount, c.metadata, c.embedding, now)
    );
    stmts.push(
      db
        .prepare('INSERT INTO document_chunks_fts (chunk_id, document_id, content) VALUES (?, ?, ?)')
        .bind(c.chunkId, docId, c.content)
    );
  }

  // Batch in safe chunks of 50 statements for D1 limits
  for (let i = 0; i < stmts.length; i += 50) {
    await db.batch(stmts.slice(i, i + 50));
  }

  return {
    duplicate: false,
    doc: {
      id: docId,
      filename,
      page_count: pages.length,
      chunk_count: chunkInserts.length,
      file_size_bytes: fileSizeBytes,
      content_hash: contentHash,
      status: 'indexed',
      created_at: now,
    },
  };
}

async function extractPdfPagesEdge(bytes) {
  // Lightweight pure-JS PDF text extractor supporting uncompressed and FlateDecode streams
  const raw = new TextDecoder('latin1').decode(bytes);
  if (!raw.startsWith('%PDF-')) {
    throw new Error('El archivo subido no es un PDF válido.');
  }
  const streamRegex = /stream\r?\n([\s\S]*?)\r?\nendstream/g;
  const pageTexts = [];
  let match;

  while ((match = streamRegex.exec(raw)) !== null) {
    const startIdx = match.index;
    const headerSlice = raw.slice(Math.max(0, startIdx - 250), startIdx);
    const streamStr = match[1];
    let decoded = streamStr;

    if (/\/FlateDecode/.test(headerSlice)) {
      try {
        const sBytes = new Uint8Array(streamStr.length);
        for (let i = 0; i < streamStr.length; i++) sBytes[i] = streamStr.charCodeAt(i) & 0xff;
        const ds = new DecompressionStream('deflate');
        const writer = ds.writable.getWriter();
        writer.write(sBytes);
        writer.close();
        const outBuf = await new Response(ds.readable).arrayBuffer();
        decoded = new TextDecoder('latin1').decode(outBuf);
      } catch {
        continue;
      }
    }

    if (!decoded.includes('BT') || !decoded.includes('ET')) continue;

    const pieces = [];
    const literalRe = /\(((?:\\.|[^\\()])*)\)\s*Tj/g;
    let lm;
    while ((lm = literalRe.exec(decoded)) !== null) {
      pieces.push(unescapePdfString(lm[1]));
    }
    const arrayRe = /\[([\s\S]*?)\]\s*TJ/g;
    let am;
    while ((am = arrayRe.exec(decoded)) !== null) {
      const innerRe = /\(((?:\\.|[^\\()])*)\)/g;
      let im;
      const row = [];
      while ((im = innerRe.exec(am[1])) !== null) row.push(unescapePdfString(im[1]));
      if (row.length > 0) pieces.push(row.join(''));
    }

    const joined = pieces.join(' ').replace(/\s+/g, ' ').trim();
    if (joined.length >= 20) pageTexts.push(joined);
  }

  if (pageTexts.length === 0) {
    throw new Error(
      'Este PDF usa compresión de fuentes avanzada o imágenes escaneadas. En la demo en la nube puedes usar «Cargar demo (1 clic)» o subir un PDF con texto plano; el backend FastAPI/PyMuPDF completo soporta todo tipo de PDFs.'
    );
  }

  return pageTexts.map((text, idx) => ({ page_number: idx + 1, text }));
}

function unescapePdfString(str) {
  return str
    .replace(/\\n/g, '\n')
    .replace(/\\r/g, ' ')
    .replace(/\\t/g, ' ')
    .replace(/\\\(/g, '(')
    .replace(/\\\)/g, ')')
    .replace(/\\\\/g, '\\');
}

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    },
  });
}

function errorResponse(detail, status = 400) {
  return jsonResponse({ detail }, status);
}

function mapResultRow(r) {
  return {
    id: r.id,
    run_id: r.run_id,
    model_id: r.model_id,
    provider: r.provider,
    question_id: r.question_id,
    question: r.question,
    expected_answer: r.expected_answer,
    category: r.category,
    is_unanswerable: Boolean(r.is_unanswerable),
    answer: r.answer,
    citations: JSON.parse(r.citations_json || '[]'),
    faithfulness: Number(r.faithfulness),
    relevance: Number(r.relevance),
    correctness: Number(r.correctness),
    hallucination_detected: Boolean(r.hallucination_detected),
    reasoning: r.reasoning,
    valid_citations: Number(r.valid_citations),
    invalid_citations: Number(r.invalid_citations),
    total_citations: Number(r.total_citations),
    has_citations: Boolean(r.has_citations),
    citation_precision: Number(r.citation_precision),
    abstained: Boolean(r.abstained),
    abstention_correct: r.abstention_correct === null || r.abstention_correct === undefined ? null : Boolean(r.abstention_correct),
    tokens_in: Number(r.tokens_in),
    tokens_out: Number(r.tokens_out),
    latency_ms: Number(r.latency_ms),
    retrieval_latency_ms: Number(r.retrieval_latency_ms),
    cost_usd: Number(r.cost_usd),
    projected_monthly_cost_10k_usd: Number(r.projected_monthly_cost_10k_usd),
    error: r.error || null,
    created_at: r.created_at,
  };
}

function escapeCsvCell(value) {
  const s = value === null || value === undefined ? '' : String(value);
  if (/[",\n\r]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method.toUpperCase();

    if (method === 'OPTIONS' && path.startsWith('/api/')) {
      return new Response(null, {
        status: 204,
        headers: {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
          'Access-Control-Allow-Headers': 'Content-Type, Authorization',
        },
      });
    }

    if (!path.startsWith('/api/v1/')) {
      if (env.ASSETS) return env.ASSETS.fetch(request);
      return errorResponse('Not found', 404);
    }

    try {
      const db = env.DB;

      // GET /api/v1/health
      if (method === 'GET' && path === '/api/v1/health') {
        let connected = false;
        try {
          await db.prepare('SELECT 1 AS ok').first();
          connected = true;
        } catch {
          connected = false;
        }
        const activeReal = getActiveRealModels(env);
        const def = getDefaultRealOrMockModel(env);
        return jsonResponse({
          status: connected ? 'ok' : 'degraded',
          app_name: APP_NAME,
          version: APP_VERSION,
          database_dialect: 'd1-sqlite-fts5',
          database_connected: connected,
          llm_provider: activeReal.length > 0 ? def.provider : 'mock',
          default_model: def.model_id,
          active_real_models: activeReal.length,
          embedding_provider: 'mock',
          embedding_model: 'mock-embed-384',
        });
      }

      // POST /api/v1/documents/load-sample?sample=architecture|convenio
      if (method === 'POST' && path === '/api/v1/documents/load-sample') {
        const sampleKey = (url.searchParams.get('sample') || 'architecture').toLowerCase();
        const targetDoc = sampleKey === 'convenio' ? CONVENIO_DOCUMENT : SAMPLE_DOCUMENT;
        const hash = await sha256Hex(targetDoc.pages.map((p) => p.text).join('\n---PAGE---\n'));
        const { doc } = await indexDocumentPages(
          db,
          targetDoc.filename,
          targetDoc.file_size_bytes,
          hash,
          targetDoc.pages
        );
        return jsonResponse(doc, 200);
      }

      // POST /api/v1/documents/load-samples
      if (method === 'POST' && path === '/api/v1/documents/load-samples') {
        const loaded = [];
        for (const targetDoc of [SAMPLE_DOCUMENT, CONVENIO_DOCUMENT]) {
          const hash = await sha256Hex(targetDoc.pages.map((p) => p.text).join('\n---PAGE---\n'));
          const { doc } = await indexDocumentPages(
            db,
            targetDoc.filename,
            targetDoc.file_size_bytes,
            hash,
            targetDoc.pages
          );
          loaded.push(doc);
        }
        return jsonResponse({ documents: loaded, total: loaded.length }, 200);
      }

      // POST /api/v1/documents/upload
      if (method === 'POST' && path === '/api/v1/documents/upload') {
        const formData = await request.formData();
        const file = formData.get('file');
        if (!file || typeof file === 'string') {
          return errorResponse('Debes adjuntar un archivo PDF en el campo "file".', 400);
        }
        if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
          return errorResponse(`El archivo supera el límite de ${MAX_UPLOAD_MB} MB.`, 413);
        }
        const filename = (file.name || 'documento.pdf').trim();
        if (!filename.toLowerCase().endsWith('.pdf')) {
          return errorResponse('Solo se admiten archivos con extensión .pdf.', 400);
        }
        const buffer = await file.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        const hash = await sha256Hex(bytes);
        const pages = await extractPdfPagesEdge(bytes);
        const { doc, duplicate } = await indexDocumentPages(db, filename, file.size, hash, pages);
        if (duplicate) {
          return errorResponse(`El documento "${filename}" ya está indexado.`, 409);
        }
        return jsonResponse(doc, 201);
      }

      // GET /api/v1/documents
      if (method === 'GET' && path === '/api/v1/documents') {
        const res = await db
          .prepare(
            'SELECT id, filename, page_count, chunk_count, file_size_bytes, content_hash, status, created_at FROM documents ORDER BY created_at DESC'
          )
          .all();
        const documents = res.results || [];
        return jsonResponse({ documents, total: documents.length });
      }

      // GET /api/v1/documents/:id/chunks
      const chunksMatch = path.match(/^\/api\/v1\/documents\/([^/]+)\/chunks$/);
      if (method === 'GET' && chunksMatch) {
        const docId = decodeURIComponent(chunksMatch[1]);
        const exists = await db.prepare('SELECT id FROM documents WHERE id = ?').bind(docId).first();
        if (!exists) return errorResponse('Documento no encontrado.', 404);
        const res = await db
          .prepare(
            'SELECT id, document_id, page_number, chunk_index, content, token_count, metadata_json FROM document_chunks WHERE document_id = ? ORDER BY chunk_index ASC'
          )
          .bind(docId)
          .all();
        const chunks = (res.results || []).map((r) => ({
          id: r.id,
          document_id: r.document_id,
          page_number: r.page_number,
          chunk_index: r.chunk_index,
          content: r.content,
          token_count: r.token_count,
          metadata: JSON.parse(r.metadata_json || '{}'),
        }));
        return jsonResponse(chunks);
      }

      // DELETE /api/v1/documents/:id
      const delDocMatch = path.match(/^\/api\/v1\/documents\/([^/]+)$/);
      if (method === 'DELETE' && delDocMatch) {
        const docId = decodeURIComponent(delDocMatch[1]);
        const exists = await db.prepare('SELECT id, filename FROM documents WHERE id = ?').bind(docId).first();
        if (!exists) return errorResponse('Documento no encontrado.', 404);
        if (PROTECTED_DEMO_FILENAMES.has(String(exists.filename || '').toLowerCase())) {
          return errorResponse(
            `El documento base "${exists.filename}" está protegido en la demo pública. Solo puedes eliminar PDFs subidos por ti.`,
            403
          );
        }
        await db.batch([
          db.prepare('DELETE FROM document_chunks_fts WHERE document_id = ?').bind(docId),
          db.prepare('DELETE FROM document_chunks WHERE document_id = ?').bind(docId),
          db.prepare('DELETE FROM documents WHERE id = ?').bind(docId),
        ]);
        return jsonResponse({ deleted: true, id: docId, message: 'Documento eliminado correctamente.' });
      }

      // POST /api/v1/chat/query
      if (method === 'POST' && path === '/api/v1/chat/query') {
        if (!checkRateLimit(request, 'chat', 20, 60_000)) {
          return errorResponse(
            'Límite de velocidad alcanzado (20 consultas/min en la demo pública). Espera unos segundos y vuelve a intentarlo.',
            429
          );
        }
        const body = await request.json();
        const question = (body.question || '').trim();
        if (question.length < 2) return errorResponse('La pregunta debe tener al menos 2 caracteres.', 400);

        const searchMode = ['hybrid', 'vector', 'lexical'].includes(body.search_mode)
          ? body.search_mode
          : 'hybrid';
        const topK = Math.min(20, Math.max(1, Number(body.top_k) || 5));
        const def = getDefaultRealOrMockModel(env);
        const modelId = body.model_id || def.model_id;
        const provider = body.provider || MODEL_CATALOG[modelId]?.provider || def.provider;
        try {
          assertProviderAvailable(env, provider, modelId);
        } catch (err) {
          return errorResponse(err.message, err.status || 400);
        }

        const { chunks, latencyMs: retrievalLatencyMs } = await retrieveChunks(
          db,
          question,
          searchMode,
          topK,
          body.document_ids || null
        );
        const llmRes = await generateAnswer(env, modelId, provider, question, chunks);
        const { citations, check } = extractCitations(llmRes.text, chunks);
        const abstained = detectAbstention(llmRes.text);
        const { costUsd, projected10k } = computePricing(modelId, llmRes.tokens_in, llmRes.tokens_out);

        return jsonResponse({
          question,
          answer: llmRes.text,
          model_id: modelId,
          provider,
          search_mode: searchMode,
          citations,
          citation_check: check,
          retrieved_chunks: chunks,
          abstained,
          tokens_in: llmRes.tokens_in,
          tokens_out: llmRes.tokens_out,
          latency_ms: round(retrievalLatencyMs + llmRes.latency_ms, 2),
          retrieval_latency_ms: retrievalLatencyMs,
          cost_usd: costUsd,
          projected_monthly_cost_10k_usd: projected10k,
        });
      }

      // GET /api/v1/benchmarks/models
      if (method === 'GET' && path === '/api/v1/benchmarks/models') {
        const models = Object.values(MODEL_CATALOG).map((m) => {
          if (m.provider === 'mock') return { ...m, available: true };
          if (m.provider === 'workers_ai') {
            return { ...m, available: Boolean(env.AI && typeof env.AI.run === 'function') };
          }
          if (m.provider === 'ollama') return { ...m, available: false };
          const creds = resolveVendorCredentials(env, m.model_id);
          return { ...m, available: Boolean(creds.apiKey), required_env: creds.requiredEnv };
        });
        const def = getDefaultRealOrMockModel(env);
        return jsonResponse({
          models,
          default_model: def.model_id,
          judge_model: def.model_id,
          judge_provider: def.provider,
          ollama_available: false,
        });
      }

      // GET /api/v1/benchmarks/datasets
      if (method === 'GET' && path === '/api/v1/benchmarks/datasets') {
        return jsonResponse({
          presets: [
            {
              preset_id: 'atlaspay',
              name: DATASET_PRESETS.atlaspay.name,
              label: `AtlasPay Arquitectura v3.2 (${DATASET_PRESETS.atlaspay.items.length} preguntas)`,
              description: DATASET_PRESETS.atlaspay.description,
              total_items: DATASET_PRESETS.atlaspay.items.length,
              document_filenames: ['sample_architecture.pdf'],
            },
            {
              preset_id: 'convenio',
              name: DATASET_PRESETS.convenio.name,
              label: `Convenio TIC & Políticas RRHH 2026 (${DATASET_PRESETS.convenio.items.length} preguntas)`,
              description: DATASET_PRESETS.convenio.description,
              total_items: DATASET_PRESETS.convenio.items.length,
              document_filenames: ['convenio_tic_rrhh_2026.pdf'],
            },
            {
              preset_id: 'combined',
              name: DATASET_PRESETS.combined.name,
              label: `Suite Multi-Documento Combinada (${DATASET_PRESETS.combined.items.length} preguntas)`,
              description: DATASET_PRESETS.combined.description,
              total_items: DATASET_PRESETS.combined.items.length,
              document_filenames: ['sample_architecture.pdf', 'convenio_tic_rrhh_2026.pdf'],
            },
          ],
        });
      }

      // GET /api/v1/benchmarks/dataset/sample?preset=atlaspay|convenio|combined
      if (method === 'GET' && path === '/api/v1/benchmarks/dataset/sample') {
        const presetKey = (url.searchParams.get('preset') || 'atlaspay').toLowerCase();
        const ds = DATASET_PRESETS[presetKey] || GOLDEN_DATASET;
        return jsonResponse({
          name: ds.name,
          description: ds.description,
          version: ds.version,
          total_items: ds.items.length,
          items: ds.items,
        });
      }

      // POST /api/v1/benchmarks/run
      if (method === 'POST' && path === '/api/v1/benchmarks/run') {
        if (!checkRateLimit(request, 'bench', 6, 60_000)) {
          return errorResponse(
            'Límite de velocidad alcanzado (6 benchmarks/min en la demo pública). Espera un minuto antes de lanzar otra ejecución.',
            429
          );
        }
        const startedAll = performance.now();
        const body = await request.json();
        const name = (body.name || 'Benchmark Run').trim().slice(0, 160);
        const models = Array.isArray(body.models) ? body.models.slice(0, 10) : [];
        if (models.length === 0) return errorResponse('Selecciona al menos un modelo.', 400);
        for (const m of models) {
          const mProvider = m.provider || MODEL_CATALOG[m.model_id]?.provider || 'mock';
          try {
            assertProviderAvailable(env, mProvider, m.model_id);
          } catch (err) {
            return errorResponse(err.message, err.status || 400);
          }
        }

        const searchMode = ['hybrid', 'vector', 'lexical'].includes(body.search_mode)
          ? body.search_mode
          : 'hybrid';
        const topK = Math.min(20, Math.max(1, Number(body.top_k) || 5));
        const presetObj = DATASET_PRESETS[(body.dataset_name || 'atlaspay').toLowerCase()] || GOLDEN_DATASET;
        const questions =
          Array.isArray(body.questions) && body.questions.length > 0
            ? body.questions
            : presetObj.items;
        const datasetName = body.questions?.length ? body.dataset_name || 'custom' : presetObj.name;
        const judgeModel = body.judge_model || 'mock-rag-judge';
        const judgeProvider = body.judge_provider || 'mock';

        const runId = crypto.randomUUID();
        const createdAt = new Date().toISOString();
        const resultItems = [];

        // Cache retrieval once per unique question so multi-model benchmarks
        // stay fast and well within Cloudflare Worker/D1 subrequest limits.
        const retrievalCache = new Map();
        for (const item of questions) {
          const cacheKey = item.question_id || item.question;
          if (!retrievalCache.has(cacheKey)) {
            const retrieved = await retrieveChunks(
              db,
              item.question,
              searchMode,
              topK,
              body.document_ids || null
            );
            retrievalCache.set(cacheKey, retrieved);
          }
        }

        for (const m of models) {
          const modelId = m.model_id;
          const provider = m.provider || MODEL_CATALOG[modelId]?.provider || 'mock';

          for (const item of questions) {
            // Gentle pacing for external free-tier providers to avoid artificial 429 spikes
            if (provider !== 'mock') {
              await new Promise((resolve) => setTimeout(resolve, 250));
            }
            const resId = crypto.randomUUID();
            const itemTime = new Date().toISOString();
            try {
              const cacheKey = item.question_id || item.question;
              const { chunks, latencyMs: retMs } = retrievalCache.get(cacheKey);
              const llmRes = await generateAnswer(env, modelId, provider, item.question, chunks);
              const { citations, check } = extractCitations(llmRes.text, chunks);
              const abstained = detectAbstention(llmRes.text);
              const abstentionCorrect = item.is_unanswerable ? abstained : !abstained;
              const judge = evaluateWithMockJudge(item, llmRes.text, check, abstained, chunks);
              const { costUsd, projected10k } = computePricing(modelId, llmRes.tokens_in, llmRes.tokens_out);

              resultItems.push({
                id: resId,
                run_id: runId,
                model_id: modelId,
                provider,
                question_id: item.question_id || crypto.randomUUID(),
                question: item.question,
                expected_answer: item.expected_answer || '',
                category: item.category || 'factual',
                is_unanswerable: Boolean(item.is_unanswerable),
                answer: llmRes.text,
                citations,
                faithfulness: judge.faithfulness,
                relevance: judge.relevance,
                correctness: judge.correctness,
                hallucination_detected: judge.hallucination_detected,
                reasoning: judge.reasoning,
                valid_citations: check.valid_citations,
                invalid_citations: check.invalid_citations,
                total_citations: check.total_citations,
                has_citations: check.has_citations,
                citation_precision: check.citation_precision,
                abstained,
                abstention_correct: abstentionCorrect,
                tokens_in: llmRes.tokens_in,
                tokens_out: llmRes.tokens_out,
                latency_ms: round(retMs + llmRes.latency_ms, 2),
                retrieval_latency_ms: retMs,
                cost_usd: costUsd,
                projected_monthly_cost_10k_usd: projected10k,
                error: null,
                created_at: itemTime,
              });
            } catch (err) {
              resultItems.push({
                id: resId,
                run_id: runId,
                model_id: modelId,
                provider,
                question_id: item.question_id || crypto.randomUUID(),
                question: item.question,
                expected_answer: item.expected_answer || '',
                category: item.category || 'factual',
                is_unanswerable: Boolean(item.is_unanswerable),
                answer: '',
                citations: [],
                faithfulness: 0,
                relevance: 0,
                correctness: 0,
                hallucination_detected: false,
                reasoning: 'Error durante la evaluación.',
                valid_citations: 0,
                invalid_citations: 0,
                total_citations: 0,
                has_citations: false,
                citation_precision: 0,
                abstained: false,
                abstention_correct: null,
                tokens_in: 0,
                tokens_out: 0,
                latency_ms: 0,
                retrieval_latency_ms: 0,
                cost_usd: 0,
                projected_monthly_cost_10k_usd: 0,
                error: err instanceof Error ? err.message : String(err),
                created_at: itemTime,
              });
            }
          }
        }

        const durationMs = round(performance.now() - startedAll, 2);
        const completedAt = new Date().toISOString();
        const configObj = { search_mode: searchMode, top_k: topK, models };

        const stmts = [
          db
            .prepare(
              'INSERT INTO benchmark_runs (id, name, status, search_mode, top_k, judge_model, judge_provider, dataset_name, total_questions, total_models, duration_ms, config_json, created_at, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
            )
            .bind(
              runId,
              name,
              'completed',
              searchMode,
              topK,
              judgeModel,
              judgeProvider,
              datasetName,
              questions.length,
              models.length,
              durationMs,
              JSON.stringify(configObj),
              createdAt,
              completedAt
            ),
        ];

        for (const r of resultItems) {
          stmts.push(
            db
              .prepare(
                `INSERT INTO benchmark_results (
                  id, run_id, model_id, provider, question_id, question, expected_answer, category,
                  is_unanswerable, answer, citations_json, faithfulness, relevance, correctness,
                  hallucination_detected, reasoning, valid_citations, invalid_citations, total_citations,
                  has_citations, citation_precision, abstained, abstention_correct, tokens_in, tokens_out,
                  latency_ms, retrieval_latency_ms, cost_usd, projected_monthly_cost_10k_usd, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
              )
              .bind(
                r.id, r.run_id, r.model_id, r.provider, r.question_id, r.question, r.expected_answer, r.category,
                r.is_unanswerable ? 1 : 0, r.answer, JSON.stringify(r.citations), r.faithfulness, r.relevance, r.correctness,
                r.hallucination_detected ? 1 : 0, r.reasoning, r.valid_citations, r.invalid_citations, r.total_citations,
                r.has_citations ? 1 : 0, r.citation_precision, r.abstained ? 1 : 0,
                r.abstention_correct === null ? null : r.abstention_correct ? 1 : 0,
                r.tokens_in, r.tokens_out, r.latency_ms, r.retrieval_latency_ms, r.cost_usd, r.projected_monthly_cost_10k_usd,
                r.error, r.created_at
              )
          );
        }

        for (let i = 0; i < stmts.length; i += 50) {
          await db.batch(stmts.slice(i, i + 50));
        }

        return jsonResponse({
          id: runId,
          name,
          status: 'completed',
          search_mode: searchMode,
          top_k: topK,
          judge_model: judgeModel,
          judge_provider: judgeProvider,
          dataset_name: datasetName,
          total_questions: questions.length,
          total_models: models.length,
          duration_ms: durationMs,
          config: configObj,
          created_at: createdAt,
          completed_at: completedAt,
          model_summaries: aggregateSummaries(resultItems),
          results: resultItems,
        }, 201);
      }

      // GET /api/v1/benchmarks
      if (method === 'GET' && path === '/api/v1/benchmarks') {
        const runsRes = await db
          .prepare('SELECT * FROM benchmark_runs ORDER BY created_at DESC')
          .all();
        const allResultsRes = await db
          .prepare('SELECT * FROM benchmark_results ORDER BY model_id, question_id')
          .all();
        const resultsByRun = new Map();
        for (const row of allResultsRes.results || []) {
          const list = resultsByRun.get(row.run_id) || [];
          list.push(mapResultRow(row));
          resultsByRun.set(row.run_id, list);
        }
        const runRows = runsRes.results || [];
        const runs = runRows.map((run) => ({
          id: run.id,
          name: run.name,
          status: run.status,
          search_mode: run.search_mode,
          top_k: Number(run.top_k),
          judge_model: run.judge_model,
          judge_provider: run.judge_provider,
          dataset_name: run.dataset_name,
          total_questions: Number(run.total_questions),
          total_models: Number(run.total_models),
          duration_ms: Number(run.duration_ms),
          config: JSON.parse(run.config_json || '{}'),
          created_at: run.created_at,
          completed_at: run.completed_at,
          model_summaries: aggregateSummaries(resultsByRun.get(run.id) || []),
        }));

        return jsonResponse({ runs, total: runs.length });
      }

      // GET /api/v1/benchmarks/:id/export
      const exportMatch = path.match(/^\/api\/v1\/benchmarks\/([^/]+)\/export$/);
      if (method === 'GET' && exportMatch) {
        const runId = decodeURIComponent(exportMatch[1]);
        const fmt = (url.searchParams.get('format') || 'json').toLowerCase();
        const run = await db.prepare('SELECT * FROM benchmark_runs WHERE id = ?').bind(runId).first();
        if (!run) return errorResponse('Benchmark no encontrado.', 404);
        const resRows = await db
          .prepare('SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY model_id, question_id')
          .bind(runId)
          .all();
        const mapped = (resRows.results || []).map(mapResultRow);
        const summaries = aggregateSummaries(mapped);

        if (fmt === 'csv') {
          const headers = [
            'model_id', 'provider', 'question_id', 'category', 'is_unanswerable',
            'faithfulness', 'relevance', 'correctness', 'eval_status', 'hallucination_detected',
            'valid_citations', 'invalid_citations', 'citation_precision',
            'abstained', 'abstention_correct', 'tokens_in', 'tokens_out',
            'latency_ms', 'cost_usd', 'projected_monthly_cost_10k_usd', 'reasoning',
          ];
          const lines = [
            headers.join(','),
            ...mapped.map((r) => {
              const rowWithStatus = {
                ...r,
                eval_status: r.hallucination_detected
                  ? 'Alucinación'
                  : r.abstained && !r.is_unanswerable
                    ? 'Falsa abstención'
                    : 'Grounded',
              };
              return headers.map((h) => escapeCsvCell(rowWithStatus[h])).join(',');
            }),
          ];
          return new Response(lines.join('\r\n'), {
            status: 200,
            headers: {
              'Content-Type': 'text/csv; charset=utf-8',
              'Content-Disposition': `attachment; filename="benchmark-${runId.slice(0, 8)}.csv"`,
            },
          });
        }

        return new Response(
          JSON.stringify({ run, model_summaries: summaries, results: mapped }, null, 2),
          {
            status: 200,
            headers: {
              'Content-Type': 'application/json; charset=utf-8',
              'Content-Disposition': `attachment; filename="benchmark-${runId.slice(0, 8)}.json"`,
            },
          }
        );
      }

      // GET /api/v1/benchmarks/:id
      const getBenchMatch = path.match(/^\/api\/v1\/benchmarks\/([^/]+)$/);
      if (method === 'GET' && getBenchMatch) {
        const runId = decodeURIComponent(getBenchMatch[1]);
        const run = await db.prepare('SELECT * FROM benchmark_runs WHERE id = ?').bind(runId).first();
        if (!run) return errorResponse('Benchmark no encontrado.', 404);
        const resRows = await db
          .prepare('SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY model_id, question_id')
          .bind(runId)
          .all();
        const mapped = (resRows.results || []).map(mapResultRow);
        return jsonResponse({
          id: run.id,
          name: run.name,
          status: run.status,
          search_mode: run.search_mode,
          top_k: Number(run.top_k),
          judge_model: run.judge_model,
          judge_provider: run.judge_provider,
          dataset_name: run.dataset_name,
          total_questions: Number(run.total_questions),
          total_models: Number(run.total_models),
          duration_ms: Number(run.duration_ms),
          config: JSON.parse(run.config_json || '{}'),
          created_at: run.created_at,
          completed_at: run.completed_at,
          model_summaries: aggregateSummaries(mapped),
          results: mapped,
        });
      }

      // DELETE /api/v1/benchmarks/:id
      if (method === 'DELETE' && getBenchMatch) {
        const runId = decodeURIComponent(getBenchMatch[1]);
        const exists = await db.prepare('SELECT id FROM benchmark_runs WHERE id = ?').bind(runId).first();
        if (!exists) return errorResponse('Benchmark no encontrado.', 404);
        await db.batch([
          db.prepare('DELETE FROM benchmark_results WHERE run_id = ?').bind(runId),
          db.prepare('DELETE FROM benchmark_runs WHERE id = ?').bind(runId),
        ]);
        return jsonResponse({ deleted: true, id: runId, message: 'Benchmark eliminado correctamente.' });
      }

      return errorResponse(`Endpoint no encontrado: ${method} ${path}`, 404);
    } catch (err) {
      console.error(JSON.stringify({ level: 'error', path, method, message: err instanceof Error ? err.message : String(err) }));
      return errorResponse(err instanceof Error ? err.message : 'Error interno en el Worker.', 500);
    }
  },
};

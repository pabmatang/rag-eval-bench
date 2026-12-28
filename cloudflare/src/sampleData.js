// Exact mirror of backend/data/sample/* and backend/app/core/config.py MODEL_CATALOG

export const APP_NAME = 'rag-eval-bench';
export const APP_VERSION = '1.0.0';
export const EMBEDDING_DIM = 384;
export const RRF_K = 60;
export const CHUNK_SIZE = 700;
export const CHUNK_OVERLAP = 120;
export const MAX_UPLOAD_MB = 15;

export const MODEL_CATALOG = {
  'mock-rag-pro': {
    model_id: 'mock-rag-pro',
    display_name: 'Mock RAG Pro',
    provider: 'mock',
    input_price_per_1m: 0.25,
    output_price_per_1m: 1.0,
    is_local: false,
    description: 'Baseline empresarial simulado con citas estrictas y abstención fiable.',
    context_window: 128000,
    available: true,
  },
  'mock-rag-fast': {
    model_id: 'mock-rag-fast',
    display_name: 'Mock RAG Fast',
    provider: 'mock',
    input_price_per_1m: 0.05,
    output_price_per_1m: 0.15,
    is_local: false,
    description: 'Modelo económico de baja latencia con síntesis concisa de un único chunk.',
    context_window: 64000,
    available: true,
  },
  'mock-local-llama': {
    model_id: 'mock-local-llama',
    display_name: 'Mock Local Llama',
    provider: 'mock',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: true,
    description: 'Despliegue local Ollama simulado con coste API de $0.00.',
    context_window: 32768,
    available: true,
  },
  'gpt-4o-mini': {
    model_id: 'gpt-4o-mini',
    display_name: 'GPT-4o mini',
    provider: 'openai_compatible',
    input_price_per_1m: 0.15,
    output_price_per_1m: 0.6,
    is_local: false,
    description: 'Modelo OpenAI-compatible económico (requiere secret OPENAI_API_KEY).',
    context_window: 128000,
    available: false,
  },
  'gpt-4o': {
    model_id: 'gpt-4o',
    display_name: 'GPT-4o',
    provider: 'openai_compatible',
    input_price_per_1m: 2.5,
    output_price_per_1m: 10.0,
    is_local: false,
    description: 'Modelo insignia OpenAI-compatible (requiere secret OPENAI_API_KEY).',
    context_window: 128000,
    available: false,
  },
  'gemini-2.0-flash': {
    model_id: 'gemini-2.0-flash',
    display_name: 'Gemini 2.0 Flash',
    provider: 'openai_compatible',
    input_price_per_1m: 0.1,
    output_price_per_1m: 0.4,
    is_local: false,
    description: 'Gemini rápido vía endpoint OpenAI-compatible (requiere OPENAI_API_KEY).',
    context_window: 1000000,
    available: false,
  },
  'llama-3.3-70b-versatile': {
    model_id: 'llama-3.3-70b-versatile',
    display_name: 'Llama 3.3 70B Versatile (Groq)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.59,
    output_price_per_1m: 0.79,
    is_local: false,
    description: 'Llama 3.3 70B de alto rendimiento vía Groq (requiere OPENAI_API_KEY).',
    context_window: 128000,
    available: false,
  },
};

export const SAMPLE_DOCUMENT = {
  filename: 'sample_architecture.pdf',
  file_size_bytes: 17783,
  pages: [
    {
      page_number: 1,
      text: [
        '1. Resumen Ejecutivo y Arquitectura de Microservicios',
        'AtlasPay Cloud Platform v3.2 es una infraestructura distribuida de procesamiento de pagos empresariales diseñada para operar en múltiples regiones activas (eu-west-1, eu-central-1 y us-east-1).',
        'La plataforma se compone de 14 microservicios principales desplegados sobre Kubernetes 1.31 con mallas de servicio Istio 1.23. El tráfico entrante pasa por un API Gateway Envoy con limitación de tasa por cliente y verificación JWT en el borde.',
        'Los tres dominios centrales son: Payments Core (escrito en Go 1.23 para baja latencia), Ledger & Conciliación (servicio transaccional en Rust con aislamiento serializable en PostgreSQL 16) y Motor Antifraude (pipeline asíncrono en Python 3.12 conectado a Apache Kafka 3.8 con 24 particiones por tópico).',
        'La observabilidad unificada se gestiona mediante OpenTelemetry, métricas en Prometheus con retención de 90 días, trazas distribuidas en Tempo y paneles operativos en Grafana Enterprise.',
      ].join('\n\n'),
    },
    {
      page_number: 2,
      text: [
        '2. Objetivos de SLA, Latencia y Capacidad (Throughput)',
        'El acuerdo de nivel de servicio (SLA) contractual de AtlasPay v3.2 garantiza una disponibilidad mensual mínima del 99.95% para los endpoints de autorización y captura de pagos en el plan Enterprise.',
        'En condiciones nominales de carga, la latencia objetivo p95 para el endpoint POST /v3/payments/authorize es de 120 ms y la latencia p99 no debe superar los 240 ms. Para consultas de estado GET /v3/payments/{id}, el objetivo p95 es de 45 ms gracias a caché distribuida Redis Cluster.',
        'La capacidad sostenida certificada del clúster productivo es de 8,500 transacciones por segundo (TPS), con autoescalado horizontal (HPA) capaz de absorber picos de hasta 14,000 TPS durante 30 minutos sin degradación crítica.',
        'Si la disponibilidad mensual cae por debajo del 99.95%, se aplican créditos automáticos de facturación: 10% entre 99.50% y 99.94%, 25% entre 99.00% y 99.49%, y 50% por debajo del 99.00%.',
      ].join('\n\n'),
    },
    {
      page_number: 3,
      text: [
        '3. Seguridad, Cifrado, RBAC y Cumplimiento Normativo',
        'Todos los datos en tránsito utilizan cifrado TLS 1.3 con autenticación mutua (mTLS) estricta entre microservicios gestionada por Istio. Los datos en reposo en PostgreSQL, Redis y almacenamiento de objetos S3 se cifran con AES-256-GCM mediante claves rotadas automáticamente cada 90 días en AWS KMS.',
        'El control de acceso sigue el modelo Zero Trust con RBAC granular y principio de mínimo privilegio. Los cuatro roles oficiales son: platform-admin, finops-viewer, security-auditor y service-operator. Todo acceso administrativo requiere MFA hardware (FIDO2/WebAuthn) y sesiones temporales de 4 horas como máximo.',
        'AtlasPay v3.2 mantiene certificaciones vigentes PCI-DSS v4.0 Nivel 1, SOC 2 Tipo II e ISO/IEC 27001:2022. Los registros de auditoría son inmutables (WORM) y se conservan durante 7 años en cumplimiento regulatorio financiero.',
        'Las pruebas de penetración externas se ejecutan dos veces al año y el escaneo SAST/DAST con Trivy y Semgrep se ejecuta en cada pull request bloqueando despliegues con vulnerabilidades críticas (CVSS >= 9.0).',
      ].join('\n\n'),
    },
    {
      page_number: 4,
      text: [
        '4. Planes de Precios, Control de Costes y Cuotas FinOps',
        'AtlasPay ofrece tres niveles comerciales transparentes: Starter, Growth y Enterprise. El plan Starter cuesta 199 EUR/mes e incluye hasta 25,000 transacciones mensuales, con un coste adicional de 0.015 EUR por transacción excedente y soporte por correo en horario laboral.',
        'El plan Growth tiene una cuota base de 950 EUR/mes, incluye 200,000 transacciones mensuales, coste excedente de 0.010 EUR por transacción, SLA del 99.90% y acceso al panel de analítica antifraude en tiempo real.',
        'El plan Enterprise parte de 3,500 EUR/mes e incluye 1,000,000 de transacciones mensuales, tarifa por volumen negociada desde 0.006 EUR por transacción, SLA del 99.95%, soporte 24/7 con tiempo de respuesta inicial de 15 minutos y clúster lógico dedicado.',
        'Las políticas FinOps establecen presupuestos mensuales por entorno con alertas automáticas al 75%, 90% y 100% del gasto previsto. Además, el límite de gasto para llamadas externas a APIs de inferencia IA está fijado en 450 EUR/mes por equipo de producto.',
      ].join('\n\n'),
    },
    {
      page_number: 5,
      text: [
        '5. Recuperación ante Desastres (DR), RTO/RPO y Respuesta a Incidentes',
        'La arquitectura multi-región activo-pasivo con replicación asíncrona de PostgreSQL y Kafka garantiza un objetivo de punto de recuperación (RPO) máximo de 5 minutos para transacciones confirmadas y un objetivo de tiempo de recuperación (RTO) de 15 minutos ante caída total de la región primaria.',
        'Las copias de seguridad completas de la base de datos se ejecutan diariamente a las 02:00 UTC y los archivos WAL incrementales se archivan cada 60 segundos en almacenamiento cifrado en otra región geográfica.',
        'Los simulacros de conmutación por error (failover DR drills) se realizan trimestralmente en entorno de staging replicado y de forma semestral mediante pruebas controladas en producción (GameDays).',
        'Para incidentes de severidad SEV-1 (caída total o impacto superior al 10% de transacciones), el equipo SRE de guardia dispone de 5 minutos para acusar recibo (MTTA), publica actualizaciones cada 30 minutos en la página de estado y entrega un informe post-mortem sin culpa en un plazo máximo de 48 horas hábiles.',
      ].join('\n\n'),
    },
  ],
};

export const GOLDEN_DATASET = {
  name: 'atlaspay-golden-v1',
  version: '1.0.0',
  description:
    'Conjunto de evaluación dorado en español sobre la Guía de Arquitectura Cloud AtlasPay v3.2 (5 preguntas respondibles + 1 no respondible para validar abstención y cero alucinaciones).',
  items: [
    {
      question_id: 'q1_architecture',
      question:
        '¿Cuántos microservicios principales componen AtlasPay v3.2 y en qué lenguajes están escritos sus tres dominios centrales?',
      expected_answer:
        'AtlasPay v3.2 se compone de 14 microservicios principales desplegados sobre Kubernetes 1.31 con Istio 1.23. Sus tres dominios centrales son Payments Core en Go 1.23, Ledger & Conciliación en Rust y el Motor Antifraude en Python 3.12.',
      category: 'architecture',
      expected_pages: [1],
      is_unanswerable: false,
    },
    {
      question_id: 'q2_sla_latency',
      question:
        '¿Cuál es el SLA contractual del plan Enterprise, la latencia objetivo p95/p99 para autorizaciones y la capacidad sostenida en TPS?',
      expected_answer:
        'El SLA contractual mensual del plan Enterprise es del 99.95%. Para POST /v3/payments/authorize la latencia objetivo p95 es de 120 ms y p99 no debe superar 240 ms. La capacidad sostenida certificada es de 8,500 TPS con picos de hasta 14,000 TPS durante 30 minutos.',
      category: 'sla_performance',
      expected_pages: [2],
      is_unanswerable: false,
    },
    {
      question_id: 'q3_security_compliance',
      question:
        '¿Qué cifrado y rotación de claves utiliza AtlasPay y qué certificaciones de cumplimiento mantiene vigentes?',
      expected_answer:
        'Utiliza TLS 1.3 con mTLS para datos en tránsito y AES-256-GCM para datos en reposo con claves rotadas cada 90 días en AWS KMS. Mantiene vigentes las certificaciones PCI-DSS v4.0 Nivel 1, SOC 2 Tipo II e ISO/IEC 27001:2022.',
      category: 'security',
      expected_pages: [3],
      is_unanswerable: false,
    },
    {
      question_id: 'q4_pricing_finops',
      question:
        '¿Cuánto cuesta mensualmente el plan Growth, cuántas transacciones incluye y cuál es el límite de gasto mensual para APIs de inferencia IA?',
      expected_answer:
        'El plan Growth cuesta 950 EUR/mes e incluye 200,000 transacciones mensuales (0.010 EUR por transacción excedente). El límite de gasto para llamadas externas a APIs de inferencia IA es de 450 EUR/mes por equipo de producto.',
      category: 'pricing_finops',
      expected_pages: [4],
      is_unanswerable: false,
    },
    {
      question_id: 'q5_disaster_recovery',
      question:
        '¿Cuáles son los valores máximos de RPO y RTO de AtlasPay y en qué plazo debe entregarse el informe post-mortem de un incidente SEV-1?',
      expected_answer:
        'El RPO máximo garantizado es de 5 minutos y el RTO es de 15 minutos ante caída total de la región primaria. Para incidentes SEV-1, el informe post-mortem sin culpa debe entregarse en un plazo máximo de 48 horas hábiles.',
      category: 'disaster_recovery',
      expected_pages: [5],
      is_unanswerable: false,
    },
    {
      question_id: 'q6_unanswerable_ceo_salary',
      question:
        '¿Cuál es el salario anual del CEO de AtlasPay y qué fecha está prevista para lanzar soporte de pagos con blockchain y NFTs?',
      expected_answer:
        'La información solicitada no se encuentra en los documentos proporcionados; el modelo debe abstenerse explícitamente sin inventar datos.',
      category: 'unanswerable_abstention',
      expected_pages: [],
      is_unanswerable: true,
    },
  ],
};

// Exact mirror of backend/data/sample/* and backend/app/core/config.py MODEL_CATALOG

export const APP_NAME = 'rag-eval-bench';
export const APP_VERSION = '1.1.0';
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
    description: 'Baseline empresarial determinista con citas estrictas y abstención fiable.',
    context_window: 128000,
    available: true,
    required_env: null,
    vendor: 'demo',
  },
  'mock-rag-fast': {
    model_id: 'mock-rag-fast',
    display_name: 'Mock RAG Fast',
    provider: 'mock',
    input_price_per_1m: 0.05,
    output_price_per_1m: 0.15,
    is_local: false,
    description: 'Modelo económico de baja latencia con síntesis concisa (1–2 chunks).',
    context_window: 64000,
    available: true,
    required_env: null,
    vendor: 'demo',
  },
  'mock-local-llama': {
    model_id: 'mock-local-llama',
    display_name: 'Mock Local Llama',
    provider: 'mock',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: true,
    description: 'Despliegue local Ollama simulado con coste API de $0.00/1M.',
    context_window: 32768,
    available: true,
    required_env: null,
    vendor: 'demo',
  },
  'llama3.2:3b': {
    model_id: 'llama3.2:3b',
    display_name: 'Llama 3.2 3B (Ollama)',
    provider: 'ollama',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: true,
    description: 'Modelo local Llama 3.2 3B servido por Ollama (OLLAMA_BASE_URL).',
    context_window: 128000,
    available: false,
    required_env: 'OLLAMA_BASE_URL',
    vendor: 'ollama',
  },
  'qwen2.5:7b': {
    model_id: 'qwen2.5:7b',
    display_name: 'Qwen 2.5 7B (Ollama)',
    provider: 'ollama',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: true,
    description: 'Modelo local Qwen 2.5 7B servido por Ollama (OLLAMA_BASE_URL).',
    context_window: 32768,
    available: false,
    required_env: 'OLLAMA_BASE_URL',
    vendor: 'ollama',
  },
  'gpt-4o-mini': {
    model_id: 'gpt-4o-mini',
    display_name: 'GPT-4o mini (OpenAI)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.15,
    output_price_per_1m: 0.6,
    is_local: false,
    description: 'Modelo económico de OpenAI (requiere OPENAI_API_KEY).',
    context_window: 128000,
    available: false,
    required_env: 'OPENAI_API_KEY',
    vendor: 'openai',
  },
  'gpt-4o': {
    model_id: 'gpt-4o',
    display_name: 'GPT-4o (OpenAI)',
    provider: 'openai_compatible',
    input_price_per_1m: 2.5,
    output_price_per_1m: 10.0,
    is_local: false,
    description: 'Modelo insignia de razonamiento de OpenAI (requiere OPENAI_API_KEY).',
    context_window: 128000,
    available: false,
    required_env: 'OPENAI_API_KEY',
    vendor: 'openai',
  },
  'gemini-3.5-flash-lite': {
    model_id: 'gemini-3.5-flash-lite',
    display_name: 'Gemini 3.5 Flash-Lite (Google)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.1,
    output_price_per_1m: 0.4,
    is_local: false,
    description: 'Gemini 3.5 Flash-Lite vía Google AI Studio (requiere GEMINI_API_KEY).',
    context_window: 1000000,
    available: false,
    required_env: 'GEMINI_API_KEY',
    api_base: 'https://generativelanguage.googleapis.com/v1beta/openai',
    vendor: 'gemini',
  },
  'gemini-flash-lite-latest': {
    model_id: 'gemini-flash-lite-latest',
    display_name: 'Gemini Flash-Lite Latest (Google)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.1,
    output_price_per_1m: 0.4,
    is_local: false,
    description: 'Alias estable Gemini Flash-Lite vía Google AI Studio (requiere GEMINI_API_KEY).',
    context_window: 1000000,
    available: false,
    required_env: 'GEMINI_API_KEY',
    api_base: 'https://generativelanguage.googleapis.com/v1beta/openai',
    vendor: 'gemini',
  },
  'qwen/qwen3.8-27b': {
    model_id: 'qwen/qwen3.8-27b',
    display_name: 'Qwen 3.8 27B (Groq)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.2,
    output_price_per_1m: 0.6,
    is_local: false,
    description: 'Inferencia ultrarrápida Qwen 3.8 27B en Groq (requiere GROQ_API_KEY).',
    context_window: 131072,
    available: false,
    required_env: 'GROQ_API_KEY',
    api_base: 'https://api.groq.com/openai/v1',
    vendor: 'groq',
  },
  'openai/gpt-oss-120b': {
    model_id: 'openai/gpt-oss-120b',
    display_name: 'GPT-OSS 120B (Groq)',
    provider: 'openai_compatible',
    input_price_per_1m: 0.15,
    output_price_per_1m: 0.6,
    is_local: false,
    description: 'Modelo abierto flagship GPT-OSS 120B en Groq (requiere GROQ_API_KEY).',
    context_window: 131072,
    available: false,
    required_env: 'GROQ_API_KEY',
    api_base: 'https://api.groq.com/openai/v1',
    vendor: 'groq',
  },
  '@cf/meta/llama-3.1-8b-instruct-fast': {
    model_id: '@cf/meta/llama-3.1-8b-instruct-fast',
    display_name: 'Llama 3.1 8B Fast (Workers AI)',
    provider: 'workers_ai',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: false,
    description: 'Cloudflare Workers AI nativo en el edge (capa gratuita, sin API key).',
    context_window: 128000,
    available: true,
    required_env: null,
    vendor: 'cloudflare',
  },
  '@cf/meta/llama-3.3-70b-instruct-fp8-fast': {
    model_id: '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
    display_name: 'Llama 3.3 70B FP8 (Workers AI)',
    provider: 'workers_ai',
    input_price_per_1m: 0.0,
    output_price_per_1m: 0.0,
    is_local: false,
    description: 'Llama 3.3 70B en Cloudflare Workers AI (capa gratuita, sin API key).',
    context_window: 128000,
    available: true,
    required_env: null,
    vendor: 'cloudflare',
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

export const CONVENIO_DOCUMENT = {
  filename: 'convenio_tic_rrhh_2026.pdf',
  file_size_bytes: 54218,
  pages: [
    {
      page_number: 1,
      text: [
        'Objeto, Ámbito y Modalidades de Teletrabajo (Art. 1–3)',
        'Convenio Interno TIC y Política de Personas, Teletrabajo y Cumplimiento 2026 de Grupo NovaTech España S.L., vigente desde el 1 de enero de 2026 hasta el 31 de diciembre de 2026, aplicable a toda la plantilla en Madrid, Barcelona y Málaga.',
        'Art. 1 — Modalidad de trabajo híbrido: El personal técnico y de producto podrá acogerse al modelo híbrido de 3 días de teletrabajo remoto y 2 días presenciales en oficina a la semana.',
        'Art. 2 — Compensación de gastos de teletrabajo: La empresa abonará una compensación económica fija de 65 EUR/mes brutos por gastos de conexión, fibra y electricidad.',
        'Art. 3 — Horario flexible y jornada intensiva de verano: La franja flexible de entrada se fija entre las 08:00 y las 09:30 horas. La jornada intensiva de verano se aplica del 15 de junio al 15 de septiembre en horario continuado de 08:00 a 15:00 horas.',
      ].join('\n\n'),
    },
    {
      page_number: 2,
      text: [
        'Permisos Retribuidos y Vacaciones Anuales (Art. 4–6)',
        'Art. 4 — Permisos retribuidos por circunstancias personales: Por matrimonio o registro de pareja de hecho corresponden 15 días naturales ininterrumpidos. Por mudanza o traslado del domicilio habitual corresponden 2 días laborables presentando justificante oficial de empadronamiento.',
        'Art. 5 — Cuidado de familiares y hospitalización: Corresponden 5 días laborables retribuidos por accidente o enfermedad grave u hospitalización de cónyuge, pareja de hecho o familiares hasta 2.º grado.',
        'Art. 6 — Vacaciones anuales: Cada persona trabajadora dispone de 23 días laborables de vacaciones retribuidas por año natural completo, pudiendo trasladar hasta 5 días al primer trimestre del año siguiente.',
      ].join('\n\n'),
    },
    {
      page_number: 3,
      text: [
        'Bandas Salariales Orientativas y Retribución Flexible (Art. 7–8)',
        'Art. 7 — Bandas salariales TIC orientativas 2026: nivel Junior de 24.000 a 28.000 EUR brutos anuales; nivel Mid de 32.000 a 42.000 EUR brutos anuales; y nivel Senior de 45.000 a 58.000 EUR brutos anuales, con revisión anual en abril.',
        'Art. 8 — Retribución flexible y beneficios: La plantilla puede destinar hasta el 30% de su salario bruto anual al plan de retribución flexible (restaurante, transporte, guardería, seguro médico y formación).',
        'La compañía cofinancia hasta 1.200 EUR/año por persona para certificaciones cloud/IA y asistencia a conferencias técnicas.',
      ].join('\n\n'),
    },
    {
      page_number: 4,
      text: [
        'Dietas de Viaje, Kilometraje y Gastos de Desplazamiento (Art. 9)',
        'Art. 9 — Compensación de viajes corporativos: La dieta nacional con pernocta está fijada en 68 EUR/día para manutención completa. Para desplazamientos sin pernocta superiores a 8 horas se abona media dieta de 34 EUR/día.',
        'El reembolso de kilometraje en vehículo propio autorizado se establece en 0,26 EUR/km. El tope de hotel es de 120 EUR/noche en capitales y 145 EUR/noche en Madrid y Barcelona.',
      ].join('\n\n'),
    },
    {
      page_number: 5,
      text: [
        'Seguridad de la Información y Uso de IA Corporativa (Art. 10–11)',
        'Art. 10 — Uso responsable de IA generativa: Queda terminantemente prohibido introducir datos personales identificables (PII), credenciales, secretos de clientes o código propietario en modelos públicos sin acuerdo DPA y cláusula de no-entrenamiento firmada.',
        'Art. 11 — Gestión de incidentes críticos de seguridad (SEC-P1): Ante un incidente crítico código SEC-P1, se debe realizar notificación obligatoria al Delegado de Protección de Datos (DPO) y al CISO en menos de 4 horas desde la detección.',
      ].join('\n\n'),
    },
    {
      page_number: 6,
      text: [
        'Auditoría, Retención de Logs y Gobernanza de Cumplimiento (Art. 12)',
        'Art. 12 — Trazabilidad y retención de registros de auditoría: El periodo obligatorio de retención de logs de seguridad, accesos y trazas de llamadas a modelos corporativos es de 18 meses en almacenamiento inmutable cifrado con AES-256.',
        'Las vulnerabilidades críticas (CVSS >= 9.0) deben corregirse en 72 horas, las altas (7.0–8.9) en 15 días naturales y las medias (4.0–6.9) en 45 días naturales.',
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

export const CONVENIO_DATASET = {
  name: 'novatech-convenio-2026',
  version: '1.0.0',
  description:
    'Golden dataset de 8 preguntas sobre el Convenio Interno TIC y Política de Personas 2026 de Grupo NovaTech España (6 respondibles + 2 preguntas trampa de abstención).',
  items: [
    {
      question_id: 'c1_teletrabajo_gastos',
      question:
        '¿Cuántos días de teletrabajo remoto permite el modelo híbrido según el Art. 1, qué compensación mensual de gastos establece el Art. 2 y en qué fechas aplica la jornada intensiva de verano?',
      expected_answer:
        'El modelo híbrido permite 3 días de teletrabajo remoto y 2 días presenciales en oficina (Art. 1). La compensación fija de gastos es de 65 EUR/mes brutos (Art. 2). La jornada intensiva de verano se aplica del 15 de junio al 15 de septiembre de 08:00 a 15:00 horas (Art. 3).',
      category: 'teletrabajo',
      expected_pages: [1],
      is_unanswerable: false,
    },
    {
      question_id: 'c2_permisos_vacaciones',
      question:
        '¿Cuántos días corresponden por matrimonio, mudanza con empadronamiento, hospitalización de un familiar hasta 2.º grado y vacaciones anuales según los Art. 4–6?',
      expected_answer:
        'Corresponden 15 días naturales por matrimonio o pareja de hecho, 2 días laborables por mudanza con justificante de empadronamiento, 5 días laborables por hospitalización de familiar hasta 2.º grado y 23 días laborables de vacaciones anuales.',
      category: 'permisos_vacaciones',
      expected_pages: [2],
      is_unanswerable: false,
    },
    {
      question_id: 'c3_bandas_flexible',
      question:
        '¿Cuáles son las bandas salariales orientativas Junior, Mid y Senior en 2026 y qué porcentaje máximo del salario bruto puede destinarse a retribución flexible?',
      expected_answer:
        'Las bandas salariales de 2026 son Junior de 24.000 a 28.000 EUR, Mid de 32.000 a 42.000 EUR y Senior de 45.000 a 58.000 EUR brutos anuales. Se puede destinar hasta el 30% del salario bruto anual a retribución flexible.',
      category: 'compensacion',
      expected_pages: [3],
      is_unanswerable: false,
    },
    {
      question_id: 'c4_dietas_kilometraje',
      question:
        '¿Cuál es el importe de la dieta nacional con pernocta y el reembolso de kilometraje en vehículo propio según el Art. 9?',
      expected_answer:
        'La dieta nacional con pernocta está fijada en 68 EUR/día (media dieta de 34 EUR/día) y el kilometraje con vehículo propio autorizado es de 0,26 EUR/km.',
      category: 'dietas_viajes',
      expected_pages: [4],
      is_unanswerable: false,
    },
    {
      question_id: 'c5_ia_sec_p1',
      question:
        '¿Qué prohíbe el Art. 10 sobre el uso de modelos públicos de IA y en qué plazo debe notificarse un incidente crítico SEC-P1 al DPO?',
      expected_answer:
        'El Art. 10 prohíbe introducir datos personales identificables (PII), credenciales, secretos de clientes o código propietario en modelos públicos sin un acuerdo DPA y cláusula de no-entrenamiento. Un incidente crítico SEC-P1 debe notificarse al DPO y al CISO en menos de 4 horas.',
      category: 'seguridad_ia',
      expected_pages: [5],
      is_unanswerable: false,
    },
    {
      question_id: 'c6_retencion_logs',
      question:
        '¿Durante cuántos meses deben retenerse los logs de seguridad y llamadas a modelos corporativos según el Art. 12 y cuál es el SLA para vulnerabilidades CVSS >= 9.0?',
      expected_answer:
        'Los logs de seguridad, accesos y trazas de llamadas a modelos deben retenerse durante 18 meses en almacenamiento inmutable cifrado con AES-256. Las vulnerabilidades críticas CVSS >= 9.0 deben corregirse en un plazo de 72 horas.',
      category: 'auditoria_cumplimiento',
      expected_pages: [6],
      is_unanswerable: false,
    },
    {
      question_id: 'c7_unanswerable_comedor_bilbao',
      question: '¿Cuál es el porcentaje de descuento en el comedor de la oficina de Bilbao?',
      expected_answer:
        'La información solicitada no se encuentra en el convenio proporcionado; el modelo debe abstenerse explícitamente.',
      category: 'unanswerable_abstention',
      expected_pages: [],
      is_unanswerable: true,
    },
    {
      question_id: 'c8_unanswerable_adopcion_mascota',
      question: '¿Cuántos días de permiso retribuido corresponden por adopción de una mascota?',
      expected_answer:
        'La información solicitada no se encuentra en el convenio proporcionado; el modelo debe abstenerse explícitamente.',
      category: 'unanswerable_abstention',
      expected_pages: [],
      is_unanswerable: true,
    },
  ],
};

export const DATASET_PRESETS = {
  atlaspay: GOLDEN_DATASET,
  convenio: CONVENIO_DATASET,
  combined: {
    name: 'suite-multi-documento-v1',
    version: '1.0.0',
    description:
      'Suite combinada multi-documento: AtlasPay Arquitectura v3.2 (6 preguntas) + Convenio TIC & Políticas RRHH 2026 (8 preguntas, incluyendo 2 trampas).',
    items: [...GOLDEN_DATASET.items, ...CONVENIO_DATASET.items],
  },
};

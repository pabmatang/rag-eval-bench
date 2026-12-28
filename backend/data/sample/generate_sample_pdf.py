"""Generate the 5-page Spanish technical PDF 'sample_architecture.pdf' using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import fitz  # pymupdf

PAGES: list[tuple[str, list[str]]] = [
    (
        "1. Resumen Ejecutivo y Arquitectura de Microservicios",
        [
            "AtlasPay Cloud Platform v3.2 es una infraestructura distribuida de procesamiento de "
            "pagos empresariales diseñada para operar en múltiples regiones activas (eu-west-1, "
            "eu-central-1 y us-east-1).",
            "La plataforma se compone de 14 microservicios principales desplegados sobre "
            "Kubernetes 1.31 con mallas de servicio Istio 1.23. El tráfico entrante pasa por "
            "un API Gateway Envoy con limitación de tasa por cliente y verificación JWT en "
            "el borde.",
            "Los tres dominios centrales son: Payments Core (escrito en Go 1.23 para baja "
            "latencia), Ledger & Conciliación (servicio transaccional en Rust con aislamiento "
            "serializable en PostgreSQL 16) y Motor Antifraude (pipeline asíncrono en Python "
            "3.12 conectado a Apache Kafka 3.8 con 24 particiones por tópico).",
            "La observabilidad unificada se gestiona mediante OpenTelemetry, métricas en "
            "Prometheus con retención de 90 días, trazas distribuidas en Tempo y paneles "
            "operativos en Grafana Enterprise.",
        ],
    ),
    (
        "2. Objetivos de SLA, Latencia y Capacidad (Throughput)",
        [
            "El acuerdo de nivel de servicio (SLA) contractual de AtlasPay v3.2 garantiza una "
            "disponibilidad mensual mínima del 99.95% para los endpoints de autorización y "
            "captura de pagos en el plan Enterprise.",
            "En condiciones nominales de carga, la latencia objetivo p95 para el endpoint "
            "POST /v3/payments/authorize es de 120 ms y la latencia p99 no debe superar los "
            "240 ms. Para consultas de estado GET /v3/payments/{id}, el objetivo p95 es de "
            "45 ms gracias a caché distribuida Redis Cluster.",
            "La capacidad sostenida certificada del clúster productivo es de 8,500 transacciones "
            "por segundo (TPS), con autoescalado horizontal (HPA) capaz de absorber picos de "
            "hasta 14,000 TPS durante 30 minutos sin degradación crítica.",
            "Si la disponibilidad mensual cae por debajo del 99.95%, se aplican créditos "
            "automáticos de facturación: 10% entre 99.50% y 99.94%, 25% entre 99.00% y 99.49%, "
            "y 50% por debajo del 99.00%.",
        ],
    ),
    (
        "3. Seguridad, Cifrado, RBAC y Cumplimiento Normativo",
        [
            "Todos los datos en tránsito utilizan cifrado TLS 1.3 con autenticación mutua "
            "(mTLS) estricta entre microservicios gestionada por Istio. Los datos en reposo "
            "en PostgreSQL, Redis y almacenamiento de objetos S3 se cifran con AES-256-GCM "
            "mediante claves rotadas automáticamente cada 90 días en AWS KMS.",
            "El control de acceso sigue el modelo Zero Trust con RBAC granular y principio de "
            "mínimo privilegio. Los cuatro roles oficiales son: platform-admin, finops-viewer, "
            "security-auditor y service-operator. Todo acceso administrativo requiere MFA "
            "hardware (FIDO2/WebAuthn) y sesiones temporales de 4 horas como máximo.",
            "AtlasPay v3.2 mantiene certificaciones vigentes PCI-DSS v4.0 Nivel 1, SOC 2 Tipo II "
            "e ISO/IEC 27001:2022. Los registros de auditoría son inmutables (WORM) y se "
            "conservan durante 7 años en cumplimiento regulatorio financiero.",
            "Las pruebas de penetración externas se ejecutan dos veces al año y el escaneo "
            "SAST/DAST con Trivy y Semgrep se ejecuta en cada pull request bloqueando "
            "despliegues con vulnerabilidades críticas (CVSS >= 9.0).",
        ],
    ),
    (
        "4. Planes de Precios, Control de Costes y Cuotas FinOps",
        [
            "AtlasPay ofrece tres niveles comerciales transparentes: Starter, Growth y "
            "Enterprise. El plan Starter cuesta 199 EUR/mes e incluye hasta 25,000 "
            "transacciones mensuales, con un coste adicional de 0.015 EUR por transacción "
            "excedente y soporte por correo en horario laboral.",
            "El plan Growth tiene una cuota base de 950 EUR/mes, incluye 200,000 transacciones "
            "mensuales, coste excedente de 0.010 EUR por transacción, SLA del 99.90% y acceso "
            "al panel de analítica antifraude en tiempo real.",
            "El plan Enterprise parte de 3,500 EUR/mes e incluye 1,000,000 de transacciones "
            "mensuales, tarifa por volumen negociada desde 0.006 EUR por transacción, SLA del "
            "99.95%, soporte 24/7 con tiempo de respuesta inicial de 15 minutos y clúster "
            "lógico dedicado.",
            "Las políticas FinOps establecen presupuestos mensuales por entorno con alertas "
            "automáticas al 75%, 90% y 100% del gasto previsto. Además, el límite de gasto "
            "para llamadas externas a APIs de inferencia IA está fijado en 450 EUR/mes por "
            "equipo de producto.",
        ],
    ),
    (
        "5. Recuperación ante Desastres (DR), RTO/RPO y Respuesta a Incidentes",
        [
            "La arquitectura multi-región activo-pasivo con replicación asíncrona de "
            "PostgreSQL y Kafka garantiza un objetivo de punto de recuperación (RPO) máximo "
            "de 5 minutos para transacciones confirmadas y un objetivo de tiempo de "
            "recuperación (RTO) de 15 minutos ante caída total de la región primaria.",
            "Las copias de seguridad completas de la base de datos se ejecutan diariamente "
            "a las 02:00 UTC y los archivos WAL incrementales se archivan cada 60 segundos "
            "en almacenamiento cifrado en otra región geográfica.",
            "Los simulacros de conmutación por error (failover DR drills) se realizan "
            "trimestralmente en entorno de staging replicado y de forma semestral mediante "
            "pruebas controladas en producción (GameDays).",
            "Para incidentes de severidad SEV-1 (caída total o impacto superior al 10% de "
            "transacciones), el equipo SRE de guardia dispone de 5 minutos para acusar recibo "
            "(MTTA), publica actualizaciones cada 30 minutos en la página de estado y entrega "
            "un informe post-mortem sin culpa en un plazo máximo de 48 horas hábiles.",
        ],
    ),
]


def build_sample_pdf(output_path: Path | None = None) -> Path:
    """Render the 5-page AtlasPay v3.2 architecture PDF and save it to disk."""
    target = output_path or (Path(__file__).resolve().parent / "sample_architecture.pdf")
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    try:
        for page_num, (heading, paragraphs) in enumerate(PAGES, start=1):
            page = doc.new_page(width=595, height=842)  # A4 portrait
            # Header banner
            banner = fitz.Rect(40, 36, 555, 84)
            page.draw_rect(banner, color=(0.08, 0.19, 0.36), fill=(0.08, 0.19, 0.36))
            page.insert_text(
                (56, 60),
                "GUÍA DE ARQUITECTURA CLOUD ATLASPAY v3.2",
                fontsize=13,
                fontname="helv",
                color=(1, 1, 1),
            )
            page.insert_text(
                (56, 75),
                "Documentación Técnica de Referencia  |  Uso Interno y Evaluación RAG",
                fontsize=8.5,
                fontname="helv",
                color=(0.78, 0.85, 0.96),
            )

            # Section heading
            page.insert_text(
                (42, 122),
                heading,
                fontsize=14,
                fontname="hebo",
                color=(0.08, 0.19, 0.36),
            )
            page.draw_line((42, 130), (553, 130), color=(0.20, 0.45, 0.78), width=1.2)

            # Body paragraphs
            y_cursor = 152
            for paragraph in paragraphs:
                rect = fitz.Rect(42, y_cursor, 553, y_cursor + 120)
                used = page.insert_textbox(
                    rect,
                    paragraph,
                    fontsize=10.8,
                    fontname="helv",
                    color=(0.15, 0.18, 0.22),
                    align=fitz.TEXT_ALIGN_LEFT,
                    lineheight=1.45,
                )
                # PyMuPDF returns spare height (>= 0) when text fits cleanly.
                if used >= 0:
                    consumed = 120 - used
                    y_cursor += max(56, consumed + 22)
                else:
                    y_cursor += 126

            # Footer
            page.draw_line((42, 792), (553, 792), color=(0.82, 0.85, 0.90), width=0.6)
            page.insert_text(
                (42, 810),
                "AtlasPay Cloud Engineering — Arquitectura v3.2",
                fontsize=8.5,
                fontname="helv",
                color=(0.45, 0.50, 0.58),
            )
            page.insert_text(
                (500, 810),
                f"Página {page_num} de {len(PAGES)}",
                fontsize=8.5,
                fontname="helv",
                color=(0.45, 0.50, 0.58),
            )

        doc.save(str(target), deflate=True)
    finally:
        doc.close()

    return target


if __name__ == "__main__":
    generated = build_sample_pdf()
    print(f"Generated sample PDF at: {generated}")

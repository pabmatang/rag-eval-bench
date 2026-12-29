"""Generate the 6-page Spanish corporate PDF 'convenio_tic_rrhh_2026.pdf' using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import fitz  # pymupdf

PAGES: list[tuple[str, list[str], list[list[str]] | None]] = [
    (
        "Objeto, Ámbito y Modalidades de Teletrabajo (Art. 1–3)",
        [
            "Convenio Interno TIC y Política de Personas, Teletrabajo y Cumplimiento 2026 "
            "de Grupo NovaTech España S.L., vigente desde el 1 de enero de 2026 hasta el "
            "31 de diciembre de 2026, aplicable a toda la plantilla indefinida y temporal "
            "en los centros de Madrid, Barcelona y Málaga.",
            "Art. 1 — Modalidad de trabajo híbrido: El personal técnico y de producto podrá "
            "acogerse al modelo híbrido de 3 días de teletrabajo remoto y 2 días presenciales "
            "en oficina a la semana. Los martes y jueves son días de coordinación recomendada "
            "para ceremonias ágiles y sesiones de arquitectura.",
            "Art. 2 — Compensación de gastos de teletrabajo: La empresa abonará una "
            "compensación económica fija de 65 EUR/mes brutos (exenta según normativa "
            "aplicable de suministro doméstico, fibra y electricidad) a las personas con "
            "acuerdo de teletrabajo activo igual o superior al 40% de la jornada.",
            "Art. 3 — Horario flexible y jornada intensiva de verano: La franja flexible "
            "de entrada se fija entre las 08:00 y las 09:30 horas, con pausa de comida de "
            "45 a 90 minutos. La jornada intensiva de verano se aplica del 15 de junio al "
            "15 de septiembre en horario continuado de 08:00 a 15:00 horas.",
        ],
        [
            ["Concepto", "Condición vigente 2026", "Referencia"],
            ["Modelo híbrido estándar", "3 días remoto / 2 días oficina", "Art. 1"],
            ["Compensación teletrabajo", "65 EUR/mes por gastos de conexión/energía", "Art. 2"],
            ["Entrada flexible", "08:00 – 09:30 (lunes a viernes)", "Art. 3"],
            ["Jornada intensiva verano", "15 de junio al 15 de septiembre (08:00–15:00)", "Art. 3"],
        ],
    ),
    (
        "Permisos Retribuidos y Vacaciones Anuales (Art. 4–6)",
        [
            "Art. 4 — Permisos retribuidos por circunstancias personales: El personal tendrá "
            "derecho a disfrutar de permisos retribuidos avisando con la mayor antelación "
            "posible y aportando justificante documental a People Operations en un plazo "
            "máximo de 5 días hábiles desde la reincorporación.",
            "Por matrimonio o registro de pareja de hecho corresponden 15 días naturales "
            "ininterrumpidos. Por mudanza o traslado del domicilio habitual corresponden "
            "2 días laborables presentando justificante oficial de empadronamiento o "
            "contrato de arrendamiento firmado.",
            "Art. 5 — Cuidado de familiares y hospitalización: Corresponden 5 días "
            "laborables retribuidos por accidente o enfermedad grave, hospitalización o "
            "intervención quirúrgica sin hospitalización que precise reposo domiciliario "
            "de cónyuge, pareja de hecho o familiares hasta 2.º grado de consanguinidad o "
            "afinidad.",
            "Art. 6 — Vacaciones anuales: Cada persona trabajadora dispone de 23 días "
            "laborables de vacaciones retribuidas por año natural completo, prorrateables "
            "en caso de incorporación o baja durante el ejercicio. Se recomienda disfrutar "
            "al menos 10 días consecutivos entre mayo y septiembre, pudiendo trasladar "
            "hasta 5 días pendientes al primer trimestre del año siguiente.",
        ],
        [
            ["Tipo de permiso / descanso", "Duración", "Justificante requerido"],
            ["Matrimonio o pareja de hecho", "15 días naturales", "Certificado registro civil"],
            ["Mudanza domicilio habitual", "2 días laborables", "Volante empadronamiento"],
            ["Hospitalización familiar (hasta 2.º grado)", "5 días laborables", "Parte médico"],
            ["Vacaciones anuales", "23 días laborables/año", "Aprobación en portal RRHH"],
        ],
    ),
    (
        "Bandas Salariales Orientativas y Retribución Flexible (Art. 7–8)",
        [
            "Art. 7 — Bandas salariales TIC orientativas 2026: Grupo NovaTech España publica "
            "rangos salariales brutos anuales transparentes para perfiles de ingeniería de "
            "software, datos, DevOps e IA con revisión anual en el mes de abril vinculada "
            "a evaluación de desempeño e impacto técnico.",
            "Las bandas vigentes para 2026 son: nivel Junior de 24.000 a 28.000 EUR brutos "
            "anuales; nivel Mid de 32.000 a 42.000 EUR brutos anuales; y nivel Senior de "
            "45.000 a 58.000 EUR brutos anuales. Los roles Staff o Principal disponen de "
            "banda individual fuera de convenio con bono de objetivos.",
            "Art. 8 — Retribución flexible y beneficios: La plantilla puede destinar hasta "
            "el 30% de su salario bruto anual al plan de retribución flexible, incluyendo "
            "ticket restaurante, transporte público, cheque guardería, seguro médico "
            "privado y formación técnica certificada.",
            "La compañía cofinancia además hasta 1.200 EUR/año por persona para "
            "certificaciones cloud/IA (AWS, GCP, Kubernetes, Databricks) y asistencia a "
            "conferencias técnicas aprobadas por el Engineering Manager.",
        ],
        [
            ["Nivel profesional TIC", "Banda anual bruta (EUR)", "Revisión salarial"],
            ["Junior (0–2 años)", "24.000 – 28.000 EUR", "Abril (anual)"],
            ["Mid (2–5 años)", "32.000 – 42.000 EUR", "Abril (anual)"],
            ["Senior (5+ años)", "45.000 – 58.000 EUR", "Abril (anual)"],
            ["Retribución flexible máx.", "Hasta 30% del salario bruto", "Voluntaria"],
        ],
    ),
    (
        "Dietas de Viaje, Kilometraje y Gastos de Desplazamiento (Art. 9)",
        [
            "Art. 9 — Compensación de viajes corporativos: Todo desplazamiento profesional "
            "fuera del centro de trabajo habitual debe ser preaprobado por la dirección "
            "del área en la herramienta interna TravelOps y liquidado antes del día 25 "
            "de cada mes adjuntando factura simplificada o recibo legible.",
            "La dieta nacional con pernocta está fijada en 68 EUR/día para cubrir "
            "manutención completa (desayuno, comida y cena). Para desplazamientos sin "
            "pernocta superiores a 8 horas se abona media dieta de 34 EUR/día.",
            "Cuando el empleado utilice vehículo propio autorizado para reuniones con "
            "clientes o visitas a otras sedes, el reembolso de kilometraje se establece "
            "en 0,26 EUR/km (incluyendo desgaste, seguro y combustible), excluyendo "
            "sanciones de tráfico y peajes no justificados.",
            "Los gastos de hotel en territorio nacional cuentan con un tope orientativo de "
            "120 EUR/noche en capitales de provincia y 145 EUR/noche en Madrid y Barcelona, "
            "salvo autorización expresa en temporada de congresos.",
        ],
        [
            ["Concepto de gasto", "Importe máximo 2026", "Condición de liquidación"],
            ["Dieta nacional con pernocta", "68 EUR/día", "Con justificante TravelOps"],
            ["Media dieta (sin pernocta)", "34 EUR/día", "Jornada fuera > 8 horas"],
            ["Kilometraje vehículo propio", "0,26 EUR/km", "Desplazamiento autorizado"],
            ["Alojamiento Madrid/Barcelona", "145 EUR/noche", "Tope estándar sin excepción"],
        ],
    ),
    (
        "Seguridad de la Información y Uso de IA Corporativa (Art. 10–11)",
        [
            "Art. 10 — Uso responsable de Inteligencia Artificial generativa: Queda "
            "terminantemente prohibido introducir datos personales identificables (PII), "
            "credenciales, secretos de clientes, contratos confidenciales o código fuente "
            "propietario en modelos públicos o herramientas externas de IA que no dispongan "
            "de un acuerdo DPA (Data Processing Agreement) y cláusula de no-entrenamiento "
            "firmada por Legal y Seguridad.",
            "Los equipos de ingeniería únicamente deben utilizar los gateways internos "
            "aprobados o proveedores con entorno empresarial aislado (por ejemplo, Azure "
            "OpenAI EU, Vertex AI EU o modelos locales ejecutados con Ollama). Toda "
            "salida generada por IA destinada a clientes externos requiere revisión humana "
            "obligatoria antes de su publicación.",
            "Art. 11 — Gestión de incidentes críticos de seguridad (SEC-P1): Se clasifica "
            "como incidente crítico código SEC-P1 cualquier sospecha de fuga de datos PII, "
            "compromiso de credenciales privilegiadas, ransomware o exposición pública de "
            "repositorios o claves API.",
            "Ante un incidente SEC-P1, la persona descubridora debe abrir inmediatamente "
            "un ticket prioritario en Security Desk y realizar notificación obligatoria "
            "al Delegado de Protección de Datos (DPO) y al CISO en un plazo máximo "
            "inferior a 4 horas desde la detección inicial.",
        ],
        [
            ["Clasificación / Regla", "Obligación operativa", "Plazo máximo"],
            [
                "IA pública sin DPA",
                "Prohibido subir PII o código propietario",
                "Inmediato (permanente)",
            ],
            ["Incidente crítico SEC-P1", "Notificación al DPO y CISO", "Menos de 4 horas"],
            [
                "Revisión de salidas IA",
                "Validación humana antes de enviar a cliente",
                "Pre-publicación",
            ],
        ],
    ),
    (
        "Auditoría, Retención de Logs y Gobernanza de Cumplimiento (Art. 12)",
        [
            "Art. 12 — Trazabilidad y retención de registros de auditoría: Todos los "
            "sistemas críticos de información, gateways de inferencia LLM, repositorios "
            "Git y plataformas de RRHH deben emitir registros estructurados (JSON) de "
            "acceso, consulta y cambios de permisos hacia el SIEM central.",
            "El periodo obligatorio de retención de logs de seguridad, accesos a datos "
            "y trazas de llamadas a modelos corporativos es de 18 meses en almacenamiento "
            "inmutable cifrado (AES-256) con acceso restringido al equipo de Seguridad "
            "y auditoría externa.",
            "Las vulnerabilidades detectadas en auditorías internas deberán clasificarse "
            "por severidad CVSS y corregirse en los siguientes plazos SLA internos: "
            "críticas (CVSS >= 9.0) en 72 horas, altas (7.0–8.9) en 15 días naturales y "
            "medias (4.0–6.9) en 45 días naturales.",
            "El incumplimiento grave y reiterado de las obligaciones de confidencialidad, "
            "uso autorizado de IA o notificación de incidentes SEC-P1 será evaluado por "
            "el Comité de Cumplimiento y podrá derivar en medidas disciplinarias conforme "
            "al Estatuto de los Trabajadores y la normativa RGPD/LOPDGDD vigente.",
        ],
        [
            ["Control de cumplimiento", "Estándar requerido", "Frecuencia / Retención"],
            ["Retención logs SIEM/LLM", "Almacenamiento inmutable cifrado AES-256", "18 meses"],
            ["Remediación CVSS >= 9.0", "Parcheo y verificación en producción", "72 horas"],
            ["Remediación CVSS 7.0–8.9", "Plan correctivo y despliegue", "15 días naturales"],
            ["Revisión del convenio", "Comité Paritario TIC & RRHH", "Anual (diciembre)"],
        ],
    ),
]


def _draw_table(page: fitz.Page, y_start: float, rows: list[list[str]]) -> float:
    """Draw a clean 3-column corporate summary table on the page."""
    col_x = [42.0, 224.0, 412.0, 553.0]
    row_h = 26.0
    y = y_start

    for r_idx, row in enumerate(rows):
        is_header = r_idx == 0
        bg = (
            (0.10, 0.24, 0.43)
            if is_header
            else ((0.96, 0.97, 0.99) if r_idx % 2 == 1 else (1, 1, 1))
        )
        rect = fitz.Rect(col_x[0], y, col_x[-1], y + row_h)
        page.draw_rect(rect, color=(0.80, 0.84, 0.90), fill=bg, width=0.5)

        for c_idx, cell_text in enumerate(row):
            cell_rect = fitz.Rect(col_x[c_idx] + 6, y + 6, col_x[c_idx + 1] - 4, y + row_h - 3)
            page.insert_textbox(
                cell_rect,
                cell_text,
                fontsize=8.6 if is_header else 8.4,
                fontname="hebo" if is_header else "helv",
                color=(1, 1, 1) if is_header else (0.16, 0.20, 0.26),
                align=fitz.TEXT_ALIGN_LEFT,
            )
            if c_idx > 0:
                page.draw_line(
                    (col_x[c_idx], y),
                    (col_x[c_idx], y + row_h),
                    color=(0.80, 0.84, 0.90),
                    width=0.5,
                )
        y += row_h
    return y


def build_convenio_pdf(output_path: Path | None = None) -> Path:
    """Render the 6-page Convenio TIC & RRHH 2026 PDF and save it to disk."""
    target = output_path or (Path(__file__).resolve().parent / "convenio_tic_rrhh_2026.pdf")
    target.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    try:
        for page_num, (heading, paragraphs, table_rows) in enumerate(PAGES, start=1):
            page = doc.new_page(width=595, height=842)
            banner = fitz.Rect(40, 34, 555, 84)
            page.draw_rect(banner, color=(0.07, 0.22, 0.38), fill=(0.07, 0.22, 0.38))
            page.insert_text(
                (54, 57),
                "CONVENIO INTERNO TIC Y POLÍTICA DE PERSONAS 2026",
                fontsize=12.5,
                fontname="hebo",
                color=(1, 1, 1),
            )
            page.insert_text(
                (54, 73),
                "Grupo NovaTech España S.L.  |  Teletrabajo, Beneficios, Bandas y Cumplimiento IA",
                fontsize=8.3,
                fontname="helv",
                color=(0.79, 0.86, 0.95),
            )

            page.insert_text(
                (42, 118),
                heading,
                fontsize=13.5,
                fontname="hebo",
                color=(0.07, 0.22, 0.38),
            )
            page.draw_line((42, 126), (553, 126), color=(0.18, 0.45, 0.72), width=1.1)

            y_cursor = 144.0
            for paragraph in paragraphs:
                rect = fitz.Rect(42, y_cursor, 553, y_cursor + 115)
                spare = page.insert_textbox(
                    rect,
                    paragraph,
                    fontsize=10.2,
                    fontname="helv",
                    color=(0.15, 0.19, 0.24),
                    align=fitz.TEXT_ALIGN_LEFT,
                    lineheight=1.42,
                )
                if spare >= 0:
                    consumed = 115 - spare
                    y_cursor += max(48, consumed + 16)
                else:
                    y_cursor += 118

            if table_rows:
                y_cursor = max(y_cursor + 12, 540.0)
                page.insert_text(
                    (42, y_cursor - 8),
                    "Tabla resumen de referencia",
                    fontsize=10.0,
                    fontname="hebo",
                    color=(0.12, 0.25, 0.42),
                )
                _draw_table(page, y_cursor, table_rows)

            page.draw_line((42, 792), (553, 792), color=(0.82, 0.85, 0.90), width=0.6)
            page.insert_text(
                (42, 810),
                "Grupo NovaTech España — Vigencia 01/01/2026 a 31/12/2026",
                fontsize=8.2,
                fontname="helv",
                color=(0.45, 0.50, 0.58),
            )
            page.insert_text(
                (498, 810),
                f"Página {page_num} de {len(PAGES)}",
                fontsize=8.2,
                fontname="helv",
                color=(0.45, 0.50, 0.58),
            )

        doc.save(str(target), deflate=True)
    finally:
        doc.close()

    return target


if __name__ == "__main__":
    generated = build_convenio_pdf()
    print(f"Generated sample PDF at: {generated}")

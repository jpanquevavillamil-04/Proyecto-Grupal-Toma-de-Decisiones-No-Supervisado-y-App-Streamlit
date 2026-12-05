# Grupo 1 — Asignación Óptima de Presupuesto de Marketing y Retención (CRM)

**Célula de Analítica de Clientes & Growth Marketing**  
Especialización en Ciencia de Datos · Arquitectura NoSQL (MongoDB Atlas) + Sistemas de Soporte a la Decisión (DSS)

## Integrantes

- **Jhon Panqueva**
- **Sandra Pineda**
- **Oscar Perilla**

---

## Objetivo del Proyecto

Transformar la segmentación no supervisada de clientes (extraída de `ecommerce_taller` en MongoDB Atlas) en un **Sistema de Soporte a la Decisión (DSS)** en Streamlit conectado al artefacto `artifacts/segmentacion_crm.joblib`, que permita:

1. **Arquetipos:** Explorar nombres, perfiles RFM/canales, métricas internas de validación (`K-Means` vs `GMM`) y proyección `PCA`.
2. **Simulador de Presupuesto y ROI:** Ingresar presupuesto total, ajustar tasas de conversión, costos y márgenes editables por segmento, y comparar la distribución óptima frente a una campaña masiva sin segmentar.
3. **Topes de CAC e Incentivo:** Calcular el tope máximo de adquisición (CAC) y el tope de incentivo de retención de equilibrio (y prudente) por arquetipo.
4. **Alertas de Retención y Exclusión:** Identificar los clientes de alto valor en revisión (`recencia_dias >= 342`) y simular la regla de exclusión de promociones agresivas.
5. **Evaluador de Cliente Nuevo:** Clasificar nuevos perfiles en tiempo real con el pipeline `K-Means`, consultar probabilidades suaves `GMM` (detección de transición/ambigüedad) y aplicar las reglas CRM.

---

## Estructura del Proyecto

```text
.
├── app.py                                           # Aplicación Streamlit (DSS Grupo 1)
├── segmentacion_clientes.ipynb                      # Notebook de modelado, validación y exportación
├── segmentacion_clientes.html                       # Versión HTML del notebook ejecutado
├── segmentacion_crm.py                              # Limpieza reproducible (LimpiezaCRM)
├── extract_mongo.py                                 # Pipeline de agregación en MongoDB Atlas
├── requirements.txt                                 # Dependencias (Streamlit + versiones del .joblib)
├── artifacts/
│   └── segmentacion_crm.joblib                      # Artefacto entrenado (K-Means k=2, GMM, PCA, reglas)
├── 6_Proyectos_Decision_No_Supervisado_MongoDB (1).pdf  # Guía del taller y rúbrica
└── README.md                                        # Documentación del proyecto
```

---

## Hallazgos Clave del Artefacto (`artifacts/segmentacion_crm.joblib`)

- **Corte y muestra:** `249` clientes (`498` órdenes entregadas con total positivo; ventana `2024-11-26 a 2026-11-22`).
- **Modelo seleccionado:** `K-Means` con `k = 2` (Silueta en validación = `0.367`, Davies-Bouldin = `1.048`, ARI mediano = `0.790`).
- **Modelo diagnóstico:** `GMM` con `k = 2` (Silueta = `0.275`, ARI mediano = `1.000`; `0.0%` de pertenencia ambigua en el corte).
- **Arquetipos observados:**
  - **Segmento 0** (`62` clientes, `24.9%`): mediana de `1` compra, recencia `456` días, monetario `2,295.14`.
  - **Segmento 1** (`187` clientes, `75.1%`, *Alto Valor*): mediana de `2` compras, recencia `172` días, monetario `9,491.11`, umbral de recencia P75 = `342.0` días y **`47` candidatos en revisión de retención**.
- **Vacíos de datos transparentados (no inventados):**
  - `limitar_promo_agresiva` figura en `<NA>` porque `tasa_bajo_precio_catalogo` resultó constante en `0.0%` sobre las 457 órdenes comparables (sin historial de cupones).
  - `alertas_cruce` figura en `<NA>` porque el `.joblib` corresponde a un corte único sin `RECENCIA_PREVIA`.
  - Los parámetros económicos (moneda, horizonte, conversión, márgenes y costos) se presentan en `app.py` como **supuestos editables**.

---

## Instalación y Ejecución Local

La aplicación funciona directamente con `artifacts/segmentacion_crm.joblib` (no requiere acceso activo a MongoDB Atlas ni la carpeta `datos/`).

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

> **Nota sobre versiones:** `requirements.txt` fija `pandas==3.1.1`, `numpy==2.5.5`, `scikit-learn==1.9.1` y `joblib==1.6.0` para coincidir exactamente con las versiones registradas dentro de `artifacts/segmentacion_crm.joblib`.

---

## Enlaces

- **Repositorio GitHub:** [Proyecto-Grupal-Toma-de-Decisiones-No-Supervisado-y-App-Streamlit](https://github.com/jpanquevavillamil-04/Proyecto-Grupal-Toma-de-Decisiones-No-Supervisado-y-App-Streamlit)
- **App desplegada (Streamlit Cloud):** `PENDIENTE`
- **Presentación / Video de sustentación:** `PENDIENTE`
- **Segundo corte histórico (`RECENCIA_PREVIA`) e historial de promociones:** `PENDIENTE`

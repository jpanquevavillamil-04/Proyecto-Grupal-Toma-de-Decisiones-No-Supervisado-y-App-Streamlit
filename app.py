"""Sistema de Soporte a la Decisión (DSS) — Grupo 1.

Asignación Óptima de Presupuesto de Marketing y Retención (CRM).
Integrantes: Jhon Panqueva, Sandra Pineda y Oscar Perilla.
"""

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import segmentacion_crm  # noqa: E402,F401  # Requerido para deserializar LimpiezaCRM.

RUTA_ARTEFACTO = RAIZ / "artifacts" / "segmentacion_crm.joblib"
INTEGRANTES = ["Jhon Panqueva", "Sandra Pineda", "Oscar Perilla"]

# Métricas descriptivas complementarias reportadas en la ejecución del notebook
# segmentacion_clientes.ipynb (no incluidas en el diccionario .joblib).
RESUMEN_NOTEBOOK = {
    "ordenes_entregadas": 498,
    "entregas_negativas_excluidas": 34,
    "ordenes_comparables_catalogo": 457,
    "tasa_bajo_precio_catalogo": 0.0,
    "clientes_sin_ciudad": 10,
    "pct_sin_ciudad": 4.0,
    "ari_kmeans_gmm_corte": 0.387,
    "pertenencia_ambigua_gmm_pct": 0.0,
    "gmm_conteo_corte": {0: 94, 1: 155},
    "perfil_operativo_medianas": {
        0: {"ticket_promedio": 2090.73, "entrega_promedio_dias": 54.0},
        1: {"ticket_promedio": 4607.80, "entrega_promedio_dias": 47.0},
    },
    "segmento_previo_proporciones": pd.DataFrame(
        {
            "online": [0.24, 0.22],
            "retail": [0.27, 0.25],
            "vip": [0.26, 0.27],
            "wholesale": [0.23, 0.26],
        },
        index=pd.Index([0, 1], name="segmento"),
    ),
}

st.set_page_config(
    page_title="Grupo 1 · DSS Marketing y Retención CRM",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Cargando artefacto de segmentación CRM...")
def cargar_artefacto(ruta: Path):
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el artefacto del modelo en: {ruta}")
    try:
        return joblib.load(ruta), False
    except TypeError as exc:
        # Si se ejecuta con pandas 2.x sobre un artefacto guardado con pandas 3.x,
        # StringDtype recibe un tercer argumento (na_value). Se aplica compatibilidad
        # solo como respaldo y se muestra advertencia explícita en la barra lateral.
        if "StringDtype" not in str(exc):
            raise
        orig_init = pd.StringDtype.__init__

        def _compat_init(self, storage="python", na_value=None):
            return orig_init(self, storage=storage)

        pd.StringDtype.__init__ = _compat_init
        try:
            artefacto = joblib.load(ruta)
        finally:
            pd.StringDtype.__init__ = orig_init
        return artefacto, True


def formato_moneda(valor: float, moneda: str, decimales: int = 2) -> str:
    if pd.isna(valor):
        return "N/D"
    return f"{valor:,.{decimales}f} {moneda}".strip()


def badge_supuesto(texto: str = "Supuesto editable"):
    st.caption(f"⚙️ **{texto}** — parámetro configurable por negocio (no proviene de MongoDB).")


def bloque_cierre(decision: str, riesgos: list[str]):
    st.markdown("---")
    col_dec, col_rie = st.columns(2)
    with col_dec:
        st.success(f"**Decisión recomendada**\n\n{decision}")
    with col_rie:
        lista = "\n".join(f"- {item}" for item in riesgos)
        st.warning(f"**Riesgos y limitaciones**\n\n{lista}")


def optimizar_presupuesto(presupuesto_total: float, df_entrada: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Asigna presupuesto óptimo maximizando beneficio neto esperado sujeto a topes por segmento."""
    df = df_entrada.copy()
    df["retorno_por_um"] = np.where(
        df["costo_unitario"] > 0,
        (df["tasa_conversion"] * df["margen_conversion"]) / df["costo_unitario"],
        0.0,
    )
    df["roi_segmento"] = df["retorno_por_um"] - 1.0
    df["presupuesto_max_audiencia"] = df["audiencia"] * df["costo_unitario"]
    df["presupuesto_max_politica"] = presupuesto_total * df["tope_participacion"]
    df["presupuesto_cap"] = np.minimum(df["presupuesto_max_audiencia"], df["presupuesto_max_politica"])

    # Asignación óptima greedy exacta por mayor ROI positivo (problema fraccional acotado).
    asignado_opt = {seg: 0.0 for seg in df.index}
    restante = float(presupuesto_total)
    for seg, fila in df.sort_values("roi_segmento", ascending=False).iterrows():
        if fila["roi_segmento"] <= 0 or restante <= 0:
            continue
        tomar = min(restante, float(fila["presupuesto_cap"]))
        asignado_opt[seg] = tomar
        restante -= tomar

    # Línea base: campaña masiva proporcional al tamaño de cada segmento sin discriminar ROI.
    total_clientes = df["audiencia"].sum()
    asignado_masivo = {}
    for seg, fila in df.iterrows():
        prop = fila["audiencia"] / total_clientes if total_clientes > 0 else 0.0
        asignado_masivo[seg] = min(presupuesto_total * prop, float(fila["presupuesto_max_audiencia"]))

    filas = []
    for seg, fila in df.iterrows():
        p_opt = asignado_opt[seg]
        p_mas = asignado_masivo[seg]
        c_u = float(fila["costo_unitario"])
        conv = float(fila["tasa_conversion"])
        margen = float(fila["margen_conversion"])

        imp_opt = p_opt / c_u if c_u > 0 else 0.0
        conv_opt = imp_opt * conv
        margen_bruto_opt = conv_opt * margen
        benef_opt = margen_bruto_opt - p_opt

        imp_mas = p_mas / c_u if c_u > 0 else 0.0
        conv_mas = imp_mas * conv
        margen_bruto_mas = conv_mas * margen
        benef_mas = margen_bruto_mas - p_mas

        conv_equilibrio = (c_u / margen) if margen > 0 else np.nan

        filas.append(
            {
                "segmento": seg,
                "arquetipo": fila["arquetipo"],
                "audiencia": int(fila["audiencia"]),
                "tasa_conversion_pct": conv * 100.0,
                "conv_equilibrio_pct": conv_equilibrio * 100.0 if pd.notna(conv_equilibrio) else np.nan,
                "costo_unitario": c_u,
                "margen_conversion": margen,
                "roi_unitario_pct": fila["roi_segmento"] * 100.0,
                "presupuesto_optimo": p_opt,
                "clientes_impactados_opt": imp_opt,
                "conversiones_opt": conv_opt,
                "margen_bruto_opt": margen_bruto_opt,
                "beneficio_neto_opt": benef_opt,
                "presupuesto_masivo": p_mas,
                "conversiones_masivo": conv_mas,
                "beneficio_neto_masivo": benef_mas,
            }
        )

    res = pd.DataFrame(filas).set_index("segmento")
    inv_opt = res["presupuesto_optimo"].sum()
    ben_opt = res["beneficio_neto_opt"].sum()
    inv_mas = res["presupuesto_masivo"].sum()
    ben_mas = res["beneficio_neto_masivo"].sum()

    resumen = {
        "inversion_optima": inv_opt,
        "reserva_sin_invertir": presupuesto_total - inv_opt,
        "margen_bruto_optimo": res["margen_bruto_opt"].sum(),
        "beneficio_neto_optimo": ben_opt,
        "roi_optimo_pct": (ben_opt / inv_opt * 100.0) if inv_opt > 0 else 0.0,
        "conversiones_optimas": res["conversiones_opt"].sum(),
        "inversion_masiva": inv_mas,
        "beneficio_neto_masivo": ben_mas,
        "roi_masivo_pct": (ben_mas / inv_mas * 100.0) if inv_mas > 0 else 0.0,
        "mejora_beneficio": ben_opt - ben_mas,
    }
    return res, resumen


def main():
    try:
        artefacto, usado_compat = cargar_artefacto(RUTA_ARTEFACTO)
    except Exception as exc:
        st.error(f"Error al cargar `{RUTA_ARTEFACTO}`: {exc}")
        st.stop()

    perfil = artefacto["perfil_segmentos"].copy()
    reglas = artefacto["reglas_crm"].copy()
    metricas = artefacto["metricas_validacion"].copy()
    pca = artefacto["pca"]
    pipeline = artefacto["pipeline"]
    pipeline_gmm = artefacto["gmm_diagnostico"]
    umbrales_gmm = artefacto["umbrales_gmm"]
    versiones_guardadas = artefacto["versiones"]
    columnas_entrada = artefacto["columnas_entrada"]

    # ---------------- BARRA LATERAL ----------------
    with st.sidebar:
        st.header("Grupo 1 · CRM & Growth")
        st.markdown("**Integrantes:**")
        for nombre in INTEGRANTES:
            st.markdown(f"- {nombre}")

        st.divider()
        st.subheader("⚙️ Supuestos Globales Editables")
        badge_supuesto("Aplican a los simuladores económicos")
        moneda_default = artefacto.get("moneda") or "u.m."
        moneda = st.selectbox(
            "Unidad monetaria",
            options=["u.m.", "COP", "USD", "MXN", "EUR"],
            index=0 if moneda_default not in ["COP", "USD", "MXN", "EUR"] else ["u.m.", "COP", "USD", "MXN", "EUR"].index(moneda_default),
            help="El dataset en MongoDB no especifica divisa; se usa 'u.m.' (unidades monetarias) por defecto.",
        )
        horizonte_dias = st.number_input(
            "Horizonte económico (días)",
            min_value=30,
            max_value=730,
            value=90,
            step=15,
            help="Ventana temporal para evaluar margen incremental y CAC.",
        )

        st.divider()
        st.subheader("Artefacto `.joblib`")
        st.markdown(
            f"- **Modelo ganador:** `{artefacto['algoritmo']}` (`k = {artefacto['n_segmentos']}`)\n"
            f"- **Clientes entrenamiento:** `{artefacto['n_clientes_entrenamiento_final']}`\n"
            f"- **Fecha de corte:** `{artefacto['fecha_corte']}`\n"
            f"- **Ventana:** `{artefacto['ventana_observacion']}`"
        )

        versiones_actuales = {
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        }
        diferencias = [
            f"{k}: esperado `{v}`, actual `{versiones_actuales[k]}`"
            for k, v in versiones_guardadas.items()
            if versiones_actuales.get(k) != v
        ]
        if diferencias or usado_compat:
            st.warning(
                "Desfase de versiones frente al `.joblib`:\n" + "\n".join(f"- {d}" for d in diferencias)
            )
        else:
            st.caption("✅ Entorno alineado con las versiones exactas del `.joblib`.")

    # ---------------- ENCABEZADO ----------------
    st.title("Grupo 1 · Presupuesto de Marketing y Retención CRM")
    st.caption(
        f"**Célula de Analítica de Clientes & Growth Marketing** · Integrantes: "
        f"{', '.join(INTEGRANTES)} · Modelo: `{artefacto['algoritmo']}` (`k={artefacto['n_segmentos']}`) "
        f"sobre {artefacto['n_clientes_entrenamiento_final']} clientes ({artefacto['ventana_observacion']})"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Arquetipos",
            "2. Simulador Presupuesto y ROI",
            "3. Tope CAC e Incentivo",
            "4. Alertas y Exclusión",
            "5. Evaluar Cliente Nuevo",
        ]
    )

    # =========================================================================
    # SECCIÓN 1: ARQUETIPOS
    # =========================================================================
    with tab1:
        st.header("1. Arquetipos de Clientes, Métricas y Validación")
        st.markdown(
            "Los perfiles y métricas provienen directamente del artefacto `artifacts/segmentacion_crm.joblib` "
            "entrenado sobre compras **entregadas con total positivo** (498 órdenes en 249 clientes; "
            "se excluyeron 34 tiempos de entrega negativos del promedio operativo)."
        )

        with st.expander("⚙️ Supuestos editables: nombres ejecutivos de arquetipos", expanded=False):
            badge_supuesto("Etiquetas comerciales para comunicación gerencial")
            col_n0, col_n1 = st.columns(2)
            with col_n0:
                nombre_seg0 = st.text_input(
                    "Nombre Arquetipo — Segmento 0",
                    value="Ocasionales / Inactivos de Menor Gasto",
                    key="nombre_seg0",
                )
            with col_n1:
                nombre_seg1 = st.text_input(
                    "Nombre Arquetipo — Segmento 1",
                    value="Recurrentes de Alto Valor",
                    key="nombre_seg1",
                )

        nombres_seg = {0: nombre_seg0, 1: nombre_seg1}

        # Tarjetas por arquetipo
        c0, c1 = st.columns(2)
        for col, seg_id in [(c0, 0), (c1, 1)]:
            fila = perfil.loc[seg_id]
            regla_fila = reglas.loc[seg_id]
            op_fila = RESUMEN_NOTEBOOK["perfil_operativo_medianas"][seg_id]
            with col:
                etiqueta_valor = "Alto Valor (Cuartil Superior)" if bool(regla_fila["alto_valor"]) else "Menor Valor Relativo"
                st.subheader(f"Segmento {seg_id}: {nombres_seg[seg_id]}")
                st.caption(f"Clasificación en reglas CRM: **{etiqueta_valor}**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Clientes", f"{int(fila['clientes'])}", f"{fila['proporcion']:.1%} de la base")
                m2.metric("Recencia mediana", f"{fila['recencia_dias']:.0f} días", f"P75: {regla_fila['umbral_recencia']:.1f} d")
                m3.metric("Frecuencia mediana", f"{fila['frecuencia']:.0f} compras")

                m4, m5, m6 = st.columns(3)
                m4.metric("Monetario mediano", formato_moneda(fila["monetario_total"], moneda))
                m5.metric("Ticket mediano*", formato_moneda(op_fila["ticket_promedio"], moneda))
                m6.metric("Entrega mediana*", f"{op_fila['entrega_promedio_dias']:.0f} días")

                st.markdown(
                    f"- **Tasa de reseñas (mediana):** `{fila['tasa_resenas']:.0%}`\n"
                    f"- **Mezcla de canales (media):** Mobile `{fila['frecuencia_mobile']:.1%}` · "
                    f"Web `{fila['frecuencia_web']:.1%}` · Tienda `{fila['frecuencia_store']:.1%}`"
                )

        st.caption(
            "*`ticket_promedio` y `entrega_promedio_dias` corresponden a las medianas descriptivas "
            "reportadas en `segmentacion_clientes.ipynb` (variables excluidas del entrenamiento para evitar colinealidad)."
        )

        # Tabla consolidada de perfil
        st.subheader("Tabla Comparativa de Arquetipos (Datos Observados)")
        tabla_perfil = perfil.copy()
        tabla_perfil.insert(0, "arquetipo", [nombres_seg[i] for i in tabla_perfil.index])
        tabla_perfil["ticket_promedio_mediana_nb"] = [
            RESUMEN_NOTEBOOK["perfil_operativo_medianas"][i]["ticket_promedio"] for i in tabla_perfil.index
        ]
        tabla_perfil["entrega_dias_mediana_nb"] = [
            RESUMEN_NOTEBOOK["perfil_operativo_medianas"][i]["entrega_promedio_dias"] for i in tabla_perfil.index
        ]
        st.dataframe(
            tabla_perfil.style.format(
                {
                    "clientes": "{:.0f}",
                    "proporcion": "{:.1%}",
                    "recencia_dias": "{:.0f}",
                    "frecuencia": "{:.0f}",
                    "monetario_total": "{:,.2f}",
                    "tasa_resenas": "{:.2f}",
                    "frecuencia_mobile": "{:.1%}",
                    "frecuencia_web": "{:.1%}",
                    "frecuencia_store": "{:.1%}",
                    "ticket_promedio_mediana_nb": "{:,.2f}",
                    "entrega_dias_mediana_nb": "{:.1f}",
                }
            ),
            use_container_width=True,
        )

        # Gráficos de perfiles y validación
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
            segs = [f"Seg {i}\n({int(perfil.loc[i, 'clientes'])} cli)" for i in perfil.index]
            colores = ["#64748b", "#0f766e"]

            axes[0].bar(segs, perfil["monetario_total"], color=colores)
            axes[0].set_title(f"Monetario mediano ({moneda})")
            axes[0].grid(axis="y", alpha=0.3)
            for idx, val in enumerate(perfil["monetario_total"]):
                axes[0].text(idx, val, f"{val:,.0f}", ha="center", va="bottom", fontsize=8)

            axes[1].bar(segs, perfil["recencia_dias"], color=colores)
            axes[1].set_title("Recencia mediana (días)")
            axes[1].grid(axis="y", alpha=0.3)
            for idx, val in enumerate(perfil["recencia_dias"]):
                axes[1].text(idx, val, f"{val:.0f} d", ha="center", va="bottom", fontsize=8)

            axes[2].bar(segs, perfil["frecuencia"], color=colores)
            axes[2].set_title("Frecuencia mediana")
            axes[2].set_ylim(0, max(perfil["frecuencia"]) * 1.35)
            axes[2].grid(axis="y", alpha=0.3)
            for idx, val in enumerate(perfil["frecuencia"]):
                axes[2].text(idx, val, f"{val:.0f}", ha="center", va="bottom", fontsize=8)

            fig.suptitle("Comparación RFM por Arquetipo (Medianas)", fontsize=11)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_g2:
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            canales_cols = ["frecuencia_mobile", "frecuencia_web", "frecuencia_store"]
            etiquetas_canal = ["Mobile", "Web", "Tienda (Store)"]
            x = np.arange(len(etiquetas_canal))
            ancho = 0.35
            vals0 = [perfil.loc[0, c] * 100 for c in canales_cols]
            vals1 = [perfil.loc[1, c] * 100 for c in canales_cols]

            b0 = ax.bar(x - ancho / 2, vals0, ancho, label=f"Seg 0: {nombres_seg[0]}", color="#64748b")
            b1 = ax.bar(x + ancho / 2, vals1, ancho, label=f"Seg 1: {nombres_seg[1]}", color="#0f766e")
            ax.set_xticks(x)
            ax.set_xticklabels(etiquetas_canal)
            ax.set_ylabel("Participación media (%)")
            ax.set_ylim(0, 50)
            ax.set_title("Distribución Media por Canal de Venta")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            for barras in (b0, b1):
                for barra in barras:
                    h = barra.get_height()
                    ax.text(barra.get_x() + barra.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Comparación K-Means vs GMM + PCA de centroides
        st.subheader("Rigor de Modelado: K-Means vs GMM y Proyección PCA")
        col_g3, col_g4 = st.columns(2)

        with col_g3:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            for alg, color, marker in [("K-Means", "#0f766e", "o"), ("GMM", "#d97706", "s")]:
                sub = metricas[metricas["algoritmo"] == alg].sort_values("k")
                ax.plot(sub["k"], sub["silueta"], marker=marker, color=color, linewidth=2, label=f"{alg} · Silueta")
                ax.plot(sub["k"], sub["ari_mediana"], marker=marker, color=color, linestyle="--", alpha=0.65, label=f"{alg} · ARI mediano")
            ax.axhline(0.60, color="#dc2626", linestyle=":", linewidth=1.2, label="Umbral ARI mínimo (0.60)")
            ax.set_xlabel("Número de segmentos (k)")
            ax.set_ylabel("Puntaje (validación)")
            ax.set_title("Selección de k: Silueta y Estabilidad (ARI)")
            ax.set_xticks(sorted(metricas["k"].unique()))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, ncol=2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_g4:
            centroides_km = pca.transform(pipeline.named_steps["modelo"].cluster_centers_)
            medias_gmm = pca.transform(pipeline_gmm.named_steps["modelo"].means_)
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            for idx, color in [(0, "#64748b"), (1, "#0f766e")]:
                ax.scatter(
                    centroides_km[idx, 0],
                    centroides_km[idx, 1],
                    s=220,
                    c=color,
                    marker="X",
                    edgecolors="black",
                    label=f"Centroide K-Means Seg {idx}",
                    zorder=4,
                )
                ax.scatter(
                    medias_gmm[idx, 0],
                    medias_gmm[idx, 1],
                    s=150,
                    c=color,
                    marker="o",
                    alpha=0.65,
                    edgecolors="black",
                    label=f"Media GMM Comp {idx}",
                    zorder=3,
                )
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} varianza)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} varianza)")
            ax.set_title("Centroides K-Means y Medias GMM en Espacio PCA")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("Ver tabla completa de validación (K-Means vs GMM, k=2..6) y cruce con segmento previo CRM"):
            st.dataframe(
                metricas.sort_values(["elegible", "silueta"], ascending=[False, False]).style.format(
                    {
                        "silueta": "{:.3f}",
                        "davies_bouldin": "{:.3f}",
                        "calinski_harabasz": "{:.2f}",
                        "ari_mediana": "{:.3f}",
                        "ari_minimo": "{:.3f}",
                        "cuota_min_ent": "{:.1%}",
                        "cuota_min_val": "{:.1%}",
                        "bic_entrenamiento": "{:,.1f}",
                    },
                    na_rep="—",
                ),
                use_container_width=True,
            )
            st.markdown("**Cruce con la etiqueta previa del CRM (`segmento_previo`, reporte del notebook):**")
            st.dataframe(RESUMEN_NOTEBOOK["segmento_previo_proporciones"].style.format("{:.0%}"), use_container_width=True)
            st.caption(
                "Nota: La etiqueta previa del CRM (`online`, `retail`, `vip`, `wholesale`) se reparte casi "
                "uniformemente (~22% a ~27%) entre los dos segmentos RFM, lo que demuestra que el CRM anterior "
                "no distinguía el valor económico real."
            )

        bloque_cierre(
            decision=(
                f"Adoptar la segmentación **K-Means (k=2)** (Silueta = 0.367, Davies-Bouldin = 1.048) como "
                f"taxonomía operativa de CRM en reemplazo de `segmento_previo`, separando el presupuesto entre "
                f"**{nombres_seg[1]}** (75.1% de clientes, mediana {formato_moneda(perfil.loc[1, 'monetario_total'], moneda)}) "
                f"y **{nombres_seg[0]}** (24.9%, mediana {formato_moneda(perfil.loc[0, 'monetario_total'], moneda)}). "
                f"Mantener **GMM (k=2)** (ARI = 1.000) como monitor paralelo de probabilidades suaves."
            ),
            riesgos=[
                "Muestra relativamente pequeña (249 clientes y 498 órdenes entregadas en el corte 2026-11-22).",
                "En K-Means (k=2), el ARI mínimo entre réplicas fue 0.370 (mediana 0.790) y el acuerdo K-Means vs GMM en el corte completo fue moderado (ARI = 0.387).",
                "Configuraciones con k ≥ 3 no cumplieron simultáneamente estabilidad (ARI ≥ 0.60 en las 5 réplicas) y tamaño mínimo de segmento (≥ 5%).",
                "Los canales muestran pesos casi idénticos (~30%–36%) en ambos arquetipos; no deben usarse como único criterio diferenciador.",
            ],
        )

    # =========================================================================
    # SECCIÓN 2: SIMULADOR DE PRESUPUESTO Y ROI
    # =========================================================================
    with tab2:
        st.header("2. Simulador de Asignación Óptima de Presupuesto y ROI")
        badge_supuesto("Presupuesto, tasas de conversión, costos y márgenes son editables")
        st.markdown(
            "Ingresa el presupuesto total de campaña y ajusta las tasas esperadas de conversión, costo de contacto/incentivo "
            "y margen por conversión de cada arquetipo. El optimizador prioriza la inversión hacia el segmento con mayor "
            "retorno marginal positivo y la compara contra una **campaña masiva uniforme** (statu quo sin segmentar)."
        )

        col_p, col_mb = st.columns([1.2, 1.8])
        with col_p:
            presupuesto_total = st.number_input(
                f"⚙️ Presupuesto total de campaña ({moneda})",
                min_value=0.0,
                max_value=10_000_000.0,
                value=30_000.0,
                step=1_000.0,
            )
        with col_mb:
            margen_bruto_ref = st.slider(
                "⚙️ Referencia de margen bruto sobre ticket mediano (%) — guía inicial editable",
                min_value=5.0,
                max_value=70.0,
                value=25.0,
                step=1.0,
                help="Sirve como referencia editable multiplicada por el ticket mediano de cada arquetipo.",
            )

        margen_sug_0 = round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][0]["ticket_promedio"] * margen_bruto_ref / 100.0, 2)
        margen_sug_1 = round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][1]["ticket_promedio"] * margen_bruto_ref / 100.0, 2)

        col_s0, col_s1 = st.columns(2)
        parametros_sim = {}
        defaults_sim = {
            0: {"conv": 4.0, "costo": 45.0, "margen": margen_sug_0, "tope_pct": 100.0},
            1: {"conv": 12.0, "costo": 120.0, "margen": margen_sug_1, "tope_pct": 100.0},
        }
        for col, seg_id in [(col_s0, 0), (col_s1, 1)]:
            with col:
                st.subheader(f"Segmento {seg_id}: {nombres_seg[seg_id]}")
                audiencia_seg = st.number_input(
                    f"⚙️ Audiencia alcanzable (clientes) · Seg {seg_id}",
                    min_value=1,
                    max_value=100_000,
                    value=int(perfil.loc[seg_id, "clientes"]),
                    step=1,
                    key=f"sim_aud_{seg_id}",
                )
                conv_seg = st.slider(
                    f"⚙️ Tasa de conversión esperada (%) · Seg {seg_id}",
                    min_value=0.5,
                    max_value=60.0,
                    value=defaults_sim[seg_id]["conv"],
                    step=0.5,
                    key=f"sim_conv_{seg_id}",
                )
                costo_seg = st.number_input(
                    f"⚙️ Costo total por cliente impactado ({moneda}) · Seg {seg_id}",
                    min_value=1.0,
                    max_value=50_000.0,
                    value=defaults_sim[seg_id]["costo"],
                    step=5.0,
                    key=f"sim_costo_{seg_id}",
                )
                margen_seg = st.number_input(
                    f"⚙️ Margen neto por conversión ({moneda}) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=100_000.0,
                    value=float(defaults_sim[seg_id]["margen"]),
                    step=50.0,
                    help=f"Sugerencia según {margen_bruto_ref:.0f}% del ticket mediano: {defaults_sim[seg_id]['margen']:,.2f}",
                    key=f"sim_margen_{seg_id}",
                )
                tope_pct = st.slider(
                    f"⚙️ Tope máximo de presupuesto en Seg {seg_id} (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=defaults_sim[seg_id]["tope_pct"],
                    step=5.0,
                    key=f"sim_tope_{seg_id}",
                )
                parametros_sim[seg_id] = {
                    "arquetipo": nombres_seg[seg_id],
                    "audiencia": audiencia_seg,
                    "tasa_conversion": conv_seg / 100.0,
                    "costo_unitario": costo_seg,
                    "margen_conversion": margen_seg,
                    "tope_participacion": tope_pct / 100.0,
                }

        df_sim_in = pd.DataFrame.from_dict(parametros_sim, orient="index")
        res_sim, resumen_sim = optimizar_presupuesto(presupuesto_total, df_sim_in)

        st.subheader("Resultados de la Distribución Óptima vs Campaña Masiva")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Inversión óptima ejecutada",
            formato_moneda(resumen_sim["inversion_optima"], moneda),
            f"Reserva sin invertir: {formato_moneda(resumen_sim['reserva_sin_invertir'], moneda)}",
        )
        k2.metric(
            "Beneficio neto óptimo",
            formato_moneda(resumen_sim["beneficio_neto_optimo"], moneda),
            f"Δ vs masiva: {resumen_sim['mejora_beneficio']:+,.2f} {moneda}",
        )
        k3.metric(
            "ROI proyectado (Óptimo)",
            f"{resumen_sim['roi_optimo_pct']:.1f}%",
            f"Masiva: {resumen_sim['roi_masivo_pct']:.1f}%",
        )
        k4.metric(
            "Conversiones esperadas",
            f"{resumen_sim['conversiones_optimas']:.1f}",
            f"Masiva: {res_sim['conversiones_masivo'].sum():.1f}",
        )

        st.dataframe(
            res_sim[
                [
                    "arquetipo",
                    "audiencia",
                    "tasa_conversion_pct",
                    "conv_equilibrio_pct",
                    "roi_unitario_pct",
                    "presupuesto_optimo",
                    "clientes_impactados_opt",
                    "conversiones_opt",
                    "beneficio_neto_opt",
                    "presupuesto_masivo",
                    "beneficio_neto_masivo",
                ]
            ].style.format(
                {
                    "audiencia": "{:.0f}",
                    "tasa_conversion_pct": "{:.1f}%",
                    "conv_equilibrio_pct": "{:.2f}%",
                    "roi_unitario_pct": "{:+.1f}%",
                    "presupuesto_optimo": "{:,.2f}",
                    "clientes_impactados_opt": "{:.1f}",
                    "conversiones_opt": "{:.2f}",
                    "beneficio_neto_opt": "{:+,.2f}",
                    "presupuesto_masivo": "{:,.2f}",
                    "beneficio_neto_masivo": "{:+,.2f}",
                },
                na_rep="N/D",
            ),
            use_container_width=True,
        )

        # Gráficos del simulador
        col_sg1, col_sg2 = st.columns(2)
        with col_sg1:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            etiquetas = [f"Seg {i}" for i in res_sim.index]
            x = np.arange(len(etiquetas))
            w = 0.35
            ax.bar(x - w / 2, res_sim["presupuesto_optimo"], w, label="Óptimo (Modelo)", color="#0f766e")
            ax.bar(x + w / 2, res_sim["presupuesto_masivo"], w, label="Masivo (Sin segmentar)", color="#94a3b8")
            ax.set_xticks(x)
            ax.set_xticklabels(etiquetas)
            ax.set_ylabel(f"Presupuesto ({moneda})")
            ax.set_title("Asignación de Presupuesto por Segmento")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_sg2:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            pres_grid = np.linspace(0, max(presupuesto_total * 1.5, 5_000.0), 25)
            rois_opt, rois_mas = [], []
            for p_val in pres_grid:
                _, r_opt_grid = optimizar_presupuesto(float(p_val), df_sim_in)
                rois_opt.append(r_opt_grid["beneficio_neto_optimo"])
                rois_mas.append(r_opt_grid["beneficio_neto_masivo"])
            ax.plot(pres_grid, rois_opt, linewidth=2.2, color="#0f766e", label="Beneficio Neto Óptimo")
            ax.plot(pres_grid, rois_mas, linewidth=2.0, color="#94a3b8", linestyle="--", label="Beneficio Neto Masivo")
            ax.axvline(presupuesto_total, color="#d97706", linestyle=":", label="Presupuesto actual")
            ax.axhline(0, color="#dc2626", linewidth=0.8)
            ax.set_xlabel(f"Presupuesto total ({moneda})")
            ax.set_ylabel(f"Beneficio neto esperado ({moneda})")
            ax.set_title("Sensibilidad del Beneficio Neto al Presupuesto")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Texto dinámico de decisión recomendada
        partes_asignacion = [
            f"Segmento {i} ({res_sim.loc[i, 'arquetipo']}): "
            f"{formato_moneda(res_sim.loc[i, 'presupuesto_optimo'], moneda)} "
            f"(ROI unitario {res_sim.loc[i, 'roi_unitario_pct']:+.1f}%)"
            for i in res_sim.index
        ]
        bloque_cierre(
            decision=(
                f"Ejecutar **{formato_moneda(resumen_sim['inversion_optima'], moneda)}** siguiendo la asignación óptima "
                f"({'; '.join(partes_asignacion)}), logrando un ROI proyectado de **{resumen_sim['roi_optimo_pct']:.1f}%** "
                f"y una mejora de **{resumen_sim['mejora_beneficio']:+,.2f} {moneda}** frente a la campaña masiva. "
                + (
                    f"Retener **{formato_moneda(resumen_sim['reserva_sin_invertir'], moneda)}** sin gastar para evitar retorno negativo o saturación de audiencia."
                    if resumen_sim["reserva_sin_invertir"] > 0
                    else "El presupuesto queda completamente absorbido en segmentos rentables."
                )
            ),
            riesgos=[
                "Las tasas de conversión, costos unitarios y márgenes son supuestos editables; MongoDB no registra tasas históricas de respuesta a campañas.",
                "El modelo asume respuesta lineal constante dentro de cada segmento (sin rendimientos decrecientes ni fatiga por contacto).",
                "Sin grupo de control, parte de las conversiones atribuidas pueden ser compras orgánicas que ocurrirían aun sin campaña.",
            ],
        )

    # =========================================================================
    # SECCIÓN 3: TOPE DE CAC / INCENTIVO POR ARQUETIPO
    # =========================================================================
    with tab3:
        st.header("3. Tope Máximo de Inversión (CAC / Incentivo) por Arquetipo")
        badge_supuesto("Ecuaciones exactas de equilibrio de segmentacion_clientes.ipynb con supuestos editables")
        st.markdown(
            "Implementa la formulación de `escenarios_economicos` del notebook: "
            "el **Tope de CAC de equilibrio** equivale al margen esperado por adquisición en el horizonte "
            f"(`{horizonte_dias} días`), y el **Tope de incentivo de equilibrio** iguala el margen incremental neto antes del incentivo "
            "dividido por la tasa de uso del incentivo: "
            "$\\text{Tope} = \\frac{(p_1 - p_0) \\cdot M - C_c}{p_{\\text{uso}}}$."
        )

        colchon_pct = st.slider(
            "⚙️ Margen mínimo de seguridad sobre el tope de equilibrio (%)",
            min_value=0.0,
            max_value=50.0,
            value=20.0,
            step=5.0,
            help="0% corresponde al punto exacto de equilibrio; >0% define un tope operativo prudente.",
        )

        defaults_ec = {
            0: {
                "margen_adq": round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][0]["ticket_promedio"] * 0.25, 2),
                "margen_compra": round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][0]["ticket_promedio"] * 0.25, 2),
                "p0": 0.05,
                "p1": 0.12,
                "p_uso": 0.10,
                "costo_c": 15.0,
                "incentivo": 150.0,
            },
            1: {
                "margen_adq": round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][1]["ticket_promedio"] * 0.25 * 1.5, 2),
                "margen_compra": round(RESUMEN_NOTEBOOK["perfil_operativo_medianas"][1]["ticket_promedio"] * 0.25, 2),
                "p0": 0.22,
                "p1": 0.34,
                "p_uso": 0.28,
                "costo_c": 20.0,
                "incentivo": 300.0,
            },
        }

        col_e0, col_e1 = st.columns(2)
        filas_ec = []
        for col, seg_id in [(col_e0, 0), (col_e1, 1)]:
            d = defaults_ec[seg_id]
            with col:
                st.subheader(f"Segmento {seg_id}: {nombres_seg[seg_id]}")
                m_adq = st.number_input(
                    f"⚙️ Margen esperado de adquisición en {horizonte_dias}d ({moneda}) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=200_000.0,
                    value=float(d["margen_adq"]),
                    step=50.0,
                    key=f"ec_madq_{seg_id}",
                )
                m_compra = st.number_input(
                    f"⚙️ Margen por compra antes del incentivo ({moneda}) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=100_000.0,
                    value=float(d["margen_compra"]),
                    step=50.0,
                    key=f"ec_mcomp_{seg_id}",
                )
                p0 = st.slider(
                    f"⚙️ Prob. compra sin oferta (control, p0) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=0.95,
                    value=float(d["p0"]),
                    step=0.01,
                    key=f"ec_p0_{seg_id}",
                )
                p1 = st.slider(
                    f"⚙️ Prob. compra con oferta (p1 ≥ p0) · Seg {seg_id}",
                    min_value=float(p0),
                    max_value=1.0,
                    value=max(float(d["p1"]), float(p0)),
                    step=0.01,
                    key=f"ec_p1_{seg_id}",
                )
                p_uso = st.slider(
                    f"⚙️ Tasa de redención del incentivo (0 ≤ p_uso ≤ p1) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=float(p1),
                    value=min(float(d["p_uso"]), float(p1)),
                    step=0.01,
                    key=f"ec_puso_{seg_id}",
                )
                c_contacto = st.number_input(
                    f"⚙️ Costo unitario de contacto ({moneda}) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=10_000.0,
                    value=float(d["costo_c"]),
                    step=5.0,
                    key=f"ec_cc_{seg_id}",
                )
                incentivo_prop = st.number_input(
                    f"⚙️ Incentivo propuesto por redención ({moneda}) · Seg {seg_id}",
                    min_value=0.0,
                    max_value=50_000.0,
                    value=float(d["incentivo"]),
                    step=25.0,
                    key=f"ec_inc_{seg_id}",
                )

                # Fórmulas idénticas a escenarios_economicos() en segmentacion_clientes.ipynb
                excedente = (p1 - p0) * m_compra - c_contacto
                tope_inc_eq = excedente / p_uso if p_uso > 0 and excedente >= 0 else np.nan
                tope_cac_eq = max(0.0, m_adq)
                factor = 1.0 - colchon_pct / 100.0
                tope_cac_prud = tope_cac_eq * factor
                tope_inc_prud = tope_inc_eq * factor if pd.notna(tope_inc_eq) else np.nan
                margen_inc_contacto = excedente - p_uso * incentivo_prop
                costo_esperado_contacto = c_contacto + p_uso * incentivo_prop
                roi_inc = (margen_inc_contacto / costo_esperado_contacto) if costo_esperado_contacto > 0 else np.nan
                audiencia_alerta = int(reglas.loc[seg_id, "candidatos_revision"])
                audiencia_total = int(perfil.loc[seg_id, "clientes"])

                filas_ec.append(
                    {
                        "segmento": seg_id,
                        "arquetipo": nombres_seg[seg_id],
                        "tope_cac_equilibrio": tope_cac_eq,
                        "tope_cac_prudente": tope_cac_prud,
                        "tope_incentivo_equilibrio": tope_inc_eq,
                        "tope_incentivo_prudente": tope_inc_prud,
                        "incentivo_propuesto": incentivo_prop,
                        "margen_inc_por_contacto": margen_inc_contacto,
                        "roi_incremental_pct": roi_inc * 100.0 if pd.notna(roi_inc) else np.nan,
                        "audiencia_alerta": audiencia_alerta,
                        "margen_inc_sobre_alerta": audiencia_alerta * margen_inc_contacto,
                        "margen_inc_sobre_segmento": audiencia_total * margen_inc_contacto,
                    }
                )

        df_ec = pd.DataFrame(filas_ec).set_index("segmento")

        st.subheader(f"Topes de CAC e Incentivo de Retención (Horizonte: {horizonte_dias} días)")
        st.dataframe(
            df_ec.style.format(
                {
                    "tope_cac_equilibrio": "{:,.2f}",
                    "tope_cac_prudente": "{:,.2f}",
                    "tope_incentivo_equilibrio": "{:,.2f}",
                    "tope_incentivo_prudente": "{:,.2f}",
                    "incentivo_propuesto": "{:,.2f}",
                    "margen_inc_por_contacto": "{:+,.2f}",
                    "roi_incremental_pct": "{:+.1f}%",
                    "audiencia_alerta": "{:.0f}",
                    "margen_inc_sobre_alerta": "{:+,.2f}",
                    "margen_inc_sobre_segmento": "{:+,.2f}",
                },
                na_rep="No viable",
            ),
            use_container_width=True,
        )

        # Gráfico comparativo de topes vs incentivo propuesto
        fig, ax = plt.subplots(figsize=(9, 3.8))
        x = np.arange(len(df_ec))
        w = 0.22
        ax.bar(x - 1.5 * w, df_ec["tope_cac_equilibrio"], w, label="Tope CAC equilibrio", color="#1d4ed8")
        ax.bar(x - 0.5 * w, df_ec["tope_incentivo_equilibrio"].fillna(0), w, label="Tope incentivo equilibrio", color="#0f766e")
        ax.bar(x + 0.5 * w, df_ec["tope_incentivo_prudente"].fillna(0), w, label=f"Tope incentivo prudente (-{colchon_pct:.0f}%)", color="#14b8a6")
        ax.bar(x + 1.5 * w, df_ec["incentivo_propuesto"], w, label="Incentivo propuesto", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Seg {i}: {df_ec.loc[i, 'arquetipo']}" for i in df_ec.index])
        ax.set_ylabel(f"Monto ({moneda})")
        ax.set_title("Comparación de Topes de Inversión vs Incentivo Propuesto")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Mensajes de viabilidad automática
        reglas_texto = []
        for seg_id, fila in df_ec.iterrows():
            tope_eq = fila["tope_incentivo_equilibrio"]
            if pd.isna(tope_eq):
                estado = "incentivo **no viable** (el margen incremental no cubre el costo de contacto)"
            elif fila["incentivo_propuesto"] <= fila["tope_incentivo_prudente"]:
                estado = f"incentivo propuesto **aprobado** (margen incremental {fila['margen_inc_por_contacto']:+,.2f} {moneda}/contacto, ROI {fila['roi_incremental_pct']:+.1f}%)"
            elif fila["incentivo_propuesto"] <= tope_eq:
                estado = "incentivo en **zona de alerta** (bajo equilibrio pero supera el tope prudente)"
            else:
                estado = "**rechazado** por superar el tope de equilibrio (destruye margen)"
            reglas_texto.append(
                f"Seg {seg_id} (Tope CAC prudente: {formato_moneda(fila['tope_cac_prudente'], moneda)}, "
                f"Tope incentivo equilibrio: {formato_moneda(tope_eq, moneda)} → {estado})"
            )

        bloque_cierre(
            decision="Aplicar topes diferenciados por arquetipo: " + " | ".join(reglas_texto) + ".",
            riesgos=[
                "Como advierte `segmentacion_clientes.ipynb`, los topes son de equilibrio bajo supuestos de margen y respuesta incremental ($p_1 - p_0$).",
                "Si la tasa de uso ($p_{\\text{uso}}$) se acerca a $p_1$ con un $p_0$ elevado, muchos clientes usarán el cupón aunque habrían comprado orgánicamente.",
                "Antes de fijar incentivos permanentes, ejecutar un piloto controlado (test A/B) para medir $p_0$, $p_1$ y $p_{\\text{uso}}$ reales.",
            ],
        )

    # =========================================================================
    # SECCIÓN 4: ALERTAS DE RETENCIÓN Y EXCLUSIÓN DE PROMOCIONES AGRESIVAS
    # =========================================================================
    with tab4:
        st.header("4. Alertas de Retención Temprana y Exclusión de Promociones Agresivas")
        st.markdown(
            "Conecta las reglas calculadas en `reglas_crm` del artefacto `.joblib` con el análisis de "
            "transición `GMM` y la política de protección de margen."
        )

        col_a1, col_a2 = st.columns(2)
        with col_a1:
            st.subheader("A. Disparadores de Retención Temprana (Datos `.joblib`)")
            st.metric(
                "Clientes de alto valor en revisión (Seg 1)",
                f"{int(reglas.loc[1, 'candidatos_revision'])} clientes",
                f"25.1% del Segmento 1 (recencia ≥ {reglas.loc[1, 'umbral_recencia']:.0f} días)",
            )
            st.dataframe(
                reglas.style.format(
                    {"umbral_recencia": "{:.2f}", "candidatos_revision": "{:.0f}"},
                    na_rep="<NA>",
                ),
                use_container_width=True,
            )
            st.info(
                "**Transparencia del corte único (`2026-11-22`):** `alertas_cruce` figura en `<NA>` porque "
                "el artefacto contiene una única fotografía temporal y no incluye `RECENCIA_PREVIA` de un corte anterior. "
                "El corte actual permite identificar los **47 candidatos en revisión** del Segmento 1 que ya igualaron o superaron el percentil 75 de recencia (`342` días)."
            )

        with col_a2:
            st.subheader("B. Exclusión de Promociones Agresivas")
            st.warning(
                "**Hallazgo en MongoDB y `.joblib`:** `limitar_promo_agresiva` aparece en `<NA>` porque "
                "`tasa_bajo_precio_catalogo` resultó constante en **`0.0%`** sobre las 457 órdenes comparables "
                "(el precio actual de catálogo no identifica exposición histórica a cupones/descuentos)."
            )
            st.markdown(
                "Regla estructural definida en `segmentacion_clientes.ipynb` (`reglas_crm`):\n"
                "```text\n"
                "limitar_promo_agresiva = (frecuencia_seg > mediana_global) & (tasa_promocion_seg < mediana_global)\n"
                "```\n"
                "Para ilustrar cómo se activa esta regla cuando el CRM capture historial de descuentos, "
                "ajusta los supuestos de sensibilidad promocional a continuación:"
            )

            badge_supuesto("Simulación de regla de exclusión al incorporar historial de ofertas")
            col_pr0, col_pr1 = st.columns(2)
            with col_pr0:
                promo_est_0 = st.slider(
                    "⚙️ Tasa estimada de compra con promo · Seg 0 (%)",
                    0.0,
                    100.0,
                    40.0,
                    step=5.0,
                    key="promo_est_0",
                )
            with col_pr1:
                promo_est_1 = st.slider(
                    "⚙️ Tasa estimada de compra con promo · Seg 1 (%)",
                    0.0,
                    100.0,
                    15.0,
                    step=5.0,
                    key="promo_est_1",
                )

            mediana_freq_global = float(perfil["frecuencia"].median())  # En el corte de 249 clientes: 2.0 (notebook)
            # En el notebook: clientes[frecuencia].median() = 2.0 y clientes[tasa_promo].median()
            # Usamos la mediana ponderada por clientes de ambos segmentos como referencia reproducible.
            mediana_promo_ref = (
                perfil.loc[0, "clientes"] * promo_est_0 + perfil.loc[1, "clientes"] * promo_est_1
            ) / perfil["clientes"].sum()

            sim_exclusion = pd.DataFrame(
                {
                    "arquetipo": [nombres_seg[0], nombres_seg[1]],
                    "clientes": [int(perfil.loc[0, "clientes"]), int(perfil.loc[1, "clientes"])],
                    "frecuencia_mediana": [float(perfil.loc[0, "frecuencia"]), float(perfil.loc[1, "frecuencia"])],
                    "monetario_mediano": [float(perfil.loc[0, "monetario_total"]), float(perfil.loc[1, "monetario_total"])],
                    "tasa_promo_supuesta_pct": [promo_est_0, promo_est_1],
                    "excluir_promo_agresiva": [
                        (perfil.loc[0, "frecuencia"] >= 2.0) and (promo_est_0 < mediana_promo_ref),
                        (perfil.loc[1, "frecuencia"] >= 2.0) and (promo_est_1 < mediana_promo_ref),
                    ],
                },
                index=pd.Index([0, 1], name="segmento"),
            )
            st.dataframe(
                sim_exclusion.style.format(
                    {
                        "frecuencia_mediana": "{:.1f}",
                        "monetario_mediano": "{:,.2f}",
                        "tasa_promo_supuesta_pct": "{:.1f}%",
                    }
                ),
                use_container_width=True,
            )

        # Gráfico de alertas y umbral de recencia
        st.subheader("Visualización de Umbrales de Recencia y Cobertura GMM")
        col_ag1, col_ag2 = st.columns(2)
        with col_ag1:
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            segs = [f"Seg 0\n({nombres_seg[0][:18]}...)", f"Seg 1\n({nombres_seg[1][:18]}...)"]
            x = np.arange(2)
            w = 0.35
            ax.bar(x - w / 2, perfil["recencia_dias"], w, label="Recencia mediana (días)", color="#64748b")
            ax.bar(x + w / 2, reglas["umbral_recencia"], w, label="Umbral alerta P75 (días)", color="#dc2626")
            ax.set_xticks(x)
            ax.set_xticklabels(segs, fontsize=8.5)
            ax.set_ylabel("Días desde última compra")
            ax.set_title("Recencia Mediana vs Umbral de Alerta (Percentil 75)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            for idx in range(2):
                ax.text(idx - w / 2, perfil.loc[idx, "recencia_dias"] + 8, f"{perfil.loc[idx, 'recencia_dias']:.0f}d", ha="center", fontsize=8)
                ax.text(idx + w / 2, reglas.loc[idx, "umbral_recencia"] + 8, f"{reglas.loc[idx, 'umbral_recencia']:.0f}d", ha="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_ag2:
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            activos = [
                int(perfil.loc[0, "clientes"]) - int(reglas.loc[0, "candidatos_revision"]),
                int(perfil.loc[1, "clientes"]) - int(reglas.loc[1, "candidatos_revision"]),
            ]
            en_alerta = [int(reglas.loc[0, "candidatos_revision"]), int(reglas.loc[1, "candidatos_revision"])]
            ax.bar(segs, activos, label="Dentro de ventana normal", color="#0f766e")
            ax.bar(segs, en_alerta, bottom=activos, label="Candidatos en alerta P75 (Alto Valor)", color="#f59e0b")
            ax.set_ylabel("Cantidad de clientes")
            ax.set_title("Clientes en Revisión de Retención por Arquetipo")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            ax.text(1, activos[1] + en_alerta[1] / 2, "47 en alerta", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown(
            f"- **Diagnóstico de transición GMM (del artefacto):** Umbrales configurados en `probabilidad < {umbrales_gmm['probabilidad']:.2f}` "
            f"o `brecha < {umbrales_gmm['brecha']:.2f}`. En el corte actual, el porcentaje de pertenencia ambigua fue "
            f"`{RESUMEN_NOTEBOOK['pertenencia_ambigua_gmm_pct']:.1f}%` (0 clientes ambiguos entre los 249)."
        )

        excluidos_sim = [f"Seg {i}" for i, r in sim_exclusion.iterrows() if r["excluir_promo_agresiva"]]
        bloque_cierre(
            decision=(
                f"1) **Retención temprana:** Activar contacto preventivo sobre los **47 clientes del Segmento 1** "
                f"con recencia ≥ **342 días**, priorizando beneficios no destructores de margen o incentivos dentro del tope de la Sección 3.\n\n"
                f"2) **Exclusión de promociones agresivas:** En el corte actual la exclusión queda pendiente de dato histórico de cupones; "
                f"bajo el escenario simulado, se recomienda excluir de descuentos agresivos a: **{', '.join(excluidos_sim) if excluidos_sim else 'ningún segmento'}**."
            ),
            riesgos=[
                "Un corte único no permite verificar si la recencia del cliente está aumentando (`alertas_cruce = <NA>`); se requiere comparar al menos dos cortes consecutivos (`RECENCIA_PREVIA`).",
                "La métrica `tasa_bajo_precio_catalogo = 0.0%` en MongoDB refleja precios actuales de catálogo, no descuentos aplicados históricamente; excluir descuentos agresivos sin historial real de ofertas puede afectar la recompra.",
                "Los 34 registros con `tiempo_entrega_dias < 0` y 10 clientes sin ciudad evidencian problemas de calidad operativa que también pueden explicar fuga silenciosa.",
            ],
        )

    # =========================================================================
    # SECCIÓN 5: EVALUAR UN CLIENTE NUEVO
    # =========================================================================
    with tab5:
        st.header("5. Evaluador en Tiempo Real de un Cliente Nuevo")
        st.markdown(
            "Ingresa las variables observadas de un cliente (respetando exactamente el esquema de entrada de "
            "`artifacts/segmentacion_crm.joblib`) para clasificarlo con **K-Means**, medir sus probabilidades suaves "
            "con **GMM** y aplicar las políticas CRM."
        )

        # Presets rápidos basados en medianas reales del corte y un caso de riesgo ilustrativo
        st.markdown("**Casos rápidos de prueba (opcional):**")
        cp1, cp2, cp3 = st.columns(3)
        if cp1.button("Cargar mediana típica Seg 0", use_container_width=True):
            st.session_state["cli_recencia"] = 456.0
            st.session_state["cli_frecuencia"] = 1
            st.session_state["cli_monetario"] = 2295.14
            st.session_state["cli_resenas"] = 1.0
            st.session_state["cli_mob"] = 33
            st.session_state["cli_web"] = 32
        if cp2.button("Cargar mediana típica Seg 1", use_container_width=True):
            st.session_state["cli_recencia"] = 172.0
            st.session_state["cli_frecuencia"] = 2
            st.session_state["cli_monetario"] = 9491.11
            st.session_state["cli_resenas"] = 1.0
            st.session_state["cli_mob"] = 34
            st.session_state["cli_web"] = 30
        if cp3.button("Cargar Alto Valor en Alerta (Seg 1)", use_container_width=True):
            st.session_state["cli_recencia"] = 380.0
            st.session_state["cli_frecuencia"] = 2
            st.session_state["cli_monetario"] = 9500.0
            st.session_state["cli_resenas"] = 1.0
            st.session_state["cli_mob"] = 35
            st.session_state["cli_web"] = 35

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            recencia_in = st.number_input(
                "Recencia (días desde última compra)",
                min_value=0.0,
                max_value=3650.0,
                value=float(st.session_state.get("cli_recencia", 180.0)),
                step=5.0,
                key="cli_recencia",
            )
            frecuencia_in = st.number_input(
                "Frecuencia (órdenes entregadas ≥ 1)",
                min_value=1,
                max_value=500,
                value=int(st.session_state.get("cli_frecuencia", 2)),
                step=1,
                key="cli_frecuencia",
            )
        with col_in2:
            monetario_in = st.number_input(
                f"Monetario total ({moneda})",
                min_value=0.0,
                max_value=1_000_000.0,
                value=float(st.session_state.get("cli_monetario", 7500.0)),
                step=100.0,
                key="cli_monetario",
            )
            tasa_resenas_in = st.slider(
                "Tasa de reseñas válidas (0.0 a 1.0)",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.get("cli_resenas", 1.0)),
                step=0.05,
                key="cli_resenas",
            )
        with col_in3:
            pct_mob = st.slider(
                "% compras Mobile",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("cli_mob", 34)),
                step=1,
                key="cli_mob",
            )
            max_web = 100 - pct_mob
            pct_web = st.slider(
                "% compras Web",
                min_value=0,
                max_value=max_web,
                value=min(int(st.session_state.get("cli_web", 33)), max_web),
                step=1,
                key="cli_web",
            )
            pct_store = 100 - pct_mob - pct_web
            st.caption(f"% compras Store (calculado para sumar 100%): **{pct_store}%**")

        df_cliente = pd.DataFrame(
            [
                {
                    "recencia_dias": float(recencia_in),
                    "frecuencia": float(frecuencia_in),
                    "monetario_total": float(monetario_in),
                    "tasa_resenas": float(tasa_resenas_in),
                    "frecuencia_mobile": pct_mob / 100.0,
                    "frecuencia_web": pct_web / 100.0,
                    "frecuencia_store": pct_store / 100.0,
                }
            ]
        )[columnas_entrada]

        # Predicción directa con el artefacto .joblib
        seg_pred = int(pipeline.predict(df_cliente)[0])
        probs_gmm = pipeline_gmm.predict_proba(df_cliente)[0]
        orden_gmm = np.argsort(probs_gmm)
        comp_principal = int(orden_gmm[-1])
        prob_max = float(probs_gmm[comp_principal])
        prob_seg = float(probs_gmm[orden_gmm[-2]])
        brecha_gmm = prob_max - prob_seg
        es_ambiguo = (prob_max < umbrales_gmm["probabilidad"]) or (brecha_gmm < umbrales_gmm["brecha"])

        # Umbral editable opcional para regla de alerta en evaluación individual
        with st.expander("⚙️ Supuesto editable: umbral de recencia para alerta individual", expanded=False):
            badge_supuesto("Por defecto usa el percentil 75 del segmento en el artefacto .joblib")
            umbral_indiv = st.number_input(
                f"Umbral de recencia (días) para Segmento {seg_pred}",
                min_value=1.0,
                max_value=2000.0,
                value=float(reglas.loc[seg_pred, "umbral_recencia"]),
                step=10.0,
            )

        es_alto_valor = bool(reglas.loc[seg_pred, "alto_valor"])
        en_alerta_retencion = es_alto_valor and (recencia_in >= umbral_indiv)
        ticket_calc = monetario_in / frecuencia_in

        st.subheader("Resultado de Clasificación y Reglas Aplicables")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Arquetipo asignado (K-Means)", f"Segmento {seg_pred}", nombres_seg[seg_pred])
        r2.metric(
            "Diagnóstico GMM",
            f"Comp. {comp_principal} ({prob_max:.1%})",
            "En transición / ambiguo" if es_ambiguo else f"Estable (brecha {brecha_gmm:.1%})",
        )
        r3.metric(
            "Alerta de retención",
            "ACTIVADA" if en_alerta_retencion else "Sin alerta",
            f"Umbral Seg {seg_pred}: {umbral_indiv:.0f} d" if es_alto_valor else "Segmento no alto valor",
        )
        r4.metric(
            "Ticket promedio calculado",
            formato_moneda(ticket_calc, moneda),
            f"Mediana Seg {seg_pred}: {formato_moneda(RESUMEN_NOTEBOOK['perfil_operativo_medianas'][seg_pred]['ticket_promedio'], moneda)}",
        )

        # Gráfico PCA ubicando al cliente nuevo frente a los centroides del modelo
        col_ng1, col_ng2 = st.columns(2)
        with col_ng1:
            z_cliente = pipeline.named_steps["preparacion"].transform(df_cliente)
            coord_cliente = pca.transform(z_cliente)[0]
            centroides_km = pca.transform(pipeline.named_steps["modelo"].cluster_centers_)

            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            for idx, color in [(0, "#64748b"), (1, "#0f766e")]:
                ax.scatter(
                    centroides_km[idx, 0],
                    centroides_km[idx, 1],
                    s=200,
                    c=color,
                    marker="X",
                    edgecolors="black",
                    label=f"Centroide Seg {idx}",
                )
            ax.scatter(
                coord_cliente[0],
                coord_cliente[1],
                s=220,
                c="#dc2626",
                marker="*",
                edgecolors="black",
                label="Cliente evaluado",
                zorder=5,
            )
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
            ax.set_title("Ubicación del Cliente en el Plano PCA del Modelo")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col_ng2:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            comps = [f"Componente GMM {i}" for i in range(len(probs_gmm))]
            ax.barh(comps, probs_gmm * 100.0, color=["#64748b", "#0f766e"])
            ax.axvline(umbrales_gmm["probabilidad"] * 100.0, color="#dc2626", linestyle="--", label=f"Umbral certeza ({umbrales_gmm['probabilidad']:.0%})")
            ax.set_xlim(0, 105)
            ax.set_xlabel("Probabilidad suave de pertenencia (%)")
            ax.set_title("Probabilidades GMM del Cliente Nuevo")
            ax.grid(axis="x", alpha=0.3)
            ax.legend(fontsize=8)
            for idx, p_val in enumerate(probs_gmm):
                ax.text(p_val * 100.0 + 1.5, idx, f"{p_val:.1%}", va="center", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("Ver vector exacto enviado al pipeline `.joblib`"):
            st.dataframe(df_cliente, use_container_width=True)

        # Decisión recomendada dinámica según el resultado del modelo
        tope_cac_cli = df_ec.loc[seg_pred, "tope_cac_prudente"]
        tope_inc_cli = df_ec.loc[seg_pred, "tope_incentivo_prudente"]
        if en_alerta_retencion:
            accion_cli = (
                f"Cliente clasificado en **Segmento {seg_pred} ({nombres_seg[seg_pred]})** con **alerta de retención activa** "
                f"(recencia {recencia_in:.0f} d ≥ {umbral_indiv:.0f} d). Ejecutar contacto de retención prioritaria con "
                f"incentivo prudente máximo de **{formato_moneda(tope_inc_cli, moneda)}** (según Sección 3), evitando descuentos masivos agresivos."
            )
        elif es_alto_valor:
            accion_cli = (
                f"Cliente activo de **alto valor (Segmento {seg_pred}: {nombres_seg[seg_pred]})** sin alerta de fuga. "
                f"Priorizar fidelización por valor agregado (sin cupón agresivo) y mantener tope CAC prudente de **{formato_moneda(tope_cac_cli, moneda)}**."
            )
        else:
            accion_cli = (
                f"Cliente de **menor valor relativo (Segmento {seg_pred}: {nombres_seg[seg_pred]})**. "
                f"Incluir únicamente en campañas de reactivación de bajo costo respetando tope de incentivo prudente de "
                f"**{formato_moneda(tope_inc_cli, moneda)}** y tope CAC prudente de **{formato_moneda(tope_cac_cli, moneda)}**."
            )
        if es_ambiguo:
            accion_cli += (
                f" ⚠️ Además, el GMM detecta **pertenencia ambigua** (probabilidad máxima {prob_max:.1%}, brecha {brecha_gmm:.1%}): "
                f"monitorear en el siguiente corte antes de aplicar cambios drásticos de política."
            )

        bloque_cierre(
            decision=accion_cli,
            riesgos=[
                "Las transformaciones (`log1p` + `RobustScaler`) utilizan medianas y rangos intercuartílicos del corte de 249 clientes (2026-11-22); valores muy atípicos pueden sesgar la distancia.",
                "Si el cliente es nuevo (frecuencia = 1), la clasificación entre Segmento 0 y 1 depende fuertemente de recencia y monto acumulado.",
                "Un único punto en el tiempo no distingue si un cliente ambiguo en GMM está mejorando o deteriorándose.",
            ],
        )

    st.divider()
    st.caption(
        f"Grupo 1 — Asignación Óptima de Presupuesto de Marketing y Retención (CRM) · "
        f"Integrantes: {', '.join(INTEGRANTES)} · Artefacto: `artifacts/segmentacion_crm.joblib`"
    )


if __name__ == "__main__":
    main()

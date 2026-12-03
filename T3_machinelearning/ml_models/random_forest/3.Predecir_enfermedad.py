from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st  # pip install streamlit

st.set_page_config(page_title="Diagnóstico clínico", page_icon="🩺", layout="centered")

# ================= ESTILO =================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap');

:root { --brasa:#e8622c; --ceniza:#ede6dd; --piedra:#9a8f84; --linea:#2e2822; --superficie:#1d1814; }

html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]) { font-family: 'Hanken Grotesk', system-ui, sans-serif; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }
.stApp {
  background: radial-gradient(900px 420px at 85% -10%, rgba(232,98,44,.10), transparent 70%), #15120f;
}
.block-container { max-width: 860px; padding-top: 3.5rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }

h1, h1 *, h2, h2 *, h3, h3 *, .serif { font-family: 'Instrument Serif', Georgia, serif !important; font-weight: 400 !important; letter-spacing: -0.01em; }
h1 { font-size: clamp(2.4rem, 6vw, 3.4rem) !important; line-height: 1.05 !important; padding: 0 0 .4rem !important; }
.subtitulo { color: var(--piedra); font-size: 1.05rem; margin: 0 0 2rem; }

/* pestañas */
[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--linea); }
[data-baseweb="tab"] { background: transparent !important; padding: 0 0 .75rem !important; color: var(--piedra); }
[data-baseweb="tab"][aria-selected="true"] { color: var(--ceniza); }
[data-baseweb="tab-highlight"] { background-color: var(--brasa) !important; }
[data-baseweb="tab-border"] { display: none; }

/* campos y desplegable */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="base-input"] {
  background: var(--superficie) !important; border-color: var(--linea) !important; border-radius: 8px !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="select"]:focus-within > div { border-color: var(--brasa) !important; }
[data-testid="stExpander"] { border: 1px solid var(--linea); border-radius: 10px; background: transparent; }
label, [data-testid="stWidgetLabel"] p { color: var(--piedra) !important; font-size: .9rem !important; }

/* botón principal */
.stButton > button {
  width: 100%; min-height: 52px; border-radius: 999px; border: 0;
  background: var(--ceniza); color: #15120f; font-weight: 600; font-size: 1rem;
  transition: background .2s, transform .1s;
}
.stButton > button:hover { background: #fff; color: #15120f; border: 0; }
.stButton > button:active { transform: scale(.99); }

/* resultado */
.resultado { border-top: 1px solid var(--linea); margin-top: 2.5rem; padding-top: 2rem; animation: aparece .5s ease-out both; }
.resultado .detalle { color: var(--piedra); margin: 0; }
.resultado .nombre { font-family: 'Instrument Serif', Georgia, serif !important; font-size: clamp(2.6rem, 8vw, 4rem);
  line-height: 1.05; color: var(--brasa); margin: .2rem 0 .3rem; }
.resultado .codigo { color: var(--piedra); font-size: .85rem; margin: 0 0 1.6rem; }
.cifras { display: flex; gap: 3rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
.cifras .etiqueta { color: var(--piedra); font-size: .85rem; margin: 0; }
.cifras .valor { font-family: 'Instrument Serif', Georgia, serif !important; font-size: 2.2rem; line-height: 1.15; margin: 0; }
.recomendacion { border-left: 2px solid var(--brasa); padding-left: 14px; margin: 1.5rem 0 1rem; }
.aviso { color: var(--piedra); font-size: .85rem; }
@keyframes aparece { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .resultado { animation: none; } }
</style>
""",
    unsafe_allow_html=True,
)

# ================= MODELO =================
BASE_DIR = Path(__file__).resolve().parent
RUTAS_MODELO = [
    BASE_DIR / "models" / "modelo_random_forest_ampliado.pkl",
    BASE_DIR / "ml_models" / "random_forest" / "models" / "modelo_random_forest_ampliado.pkl",
]


@st.cache_resource
def load_model():
    for ruta in RUTAS_MODELO:
        if ruta.exists():
            return joblib.load(ruta)
    return None


model = load_model()
if model is None:
    st.error("No se encontró el modelo entrenado. Ejecuta 2.Entrenar_modelo.py y sube la carpeta models/ al repositorio.")
    st.stop()

features = model.feature_names_in_  # 34 columnas

st.title("Sistema de Diagnóstico Clínico Avanzado")
st.markdown('<p class="subtitulo">Evaluación multidimensional (34 variables clínicas)</p>', unsafe_allow_html=True)

# ================= TABLA DE AYUDA =================
with st.expander("📚 **Tabla de ayuda: Síntomas típicos por enfermedad**"):
    st.markdown(
        """
    Selecciona los siguientes síntomas para simular cada condición:

    | Enfermedad | Síntomas / Hallazgos clave |
    |------------|----------------------------|
    | 💔 **Infarto** | Edad >45, hipertensión, diabetes, colesterol alto, fumador. Dolor torácico **opresivo** con irradiación a brazo/mandíbula, **sudoración fría**, palpitaciones, disnea. FC >100, SatO₂ <95%. |
    | 🫁 **Neumonía** | Fiebre >38°C, **escalofríos**, **tos productiva** (posible esputo hemoptoico), disnea, dolor torácico pleurítico. SatO₂ <94%. |
    | 🤧 **Gripe** | Fiebre, escalofríos, tos seca, fatiga, mareos, náuseas. Ausencia de disnea severa o dolor opresivo. |
    | 🧠 **Ansiedad** | Palpitaciones, sudoración fría, disnea (sin hipoxia), mareos, **ansiedad subjetiva** (moderada/severa), ataques de pánico, insomnio. Sin fiebre ni tos. |
    | 🤢 **Gastroenteritis** | Náuseas, vómitos, diarrea, dolor abdominal, fiebre posible (baja), fatiga. Sin síntomas respiratorios ni cardíacos. |
    """
    )
    st.caption("Usa esta guía para probar el modelo. Los valores numéricos (edad, constantes) también influyen.")

st.write("")

# ================= RECOLECCIÓN DE DATOS =================
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Signos Vitales", "❤️ Factores Riesgo", "🫀 Síntomas Cardiorrespiratorios", "🧠 Otros Síntomas"]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        edad = st.number_input("Edad (años)", 0, 120, 45)
        sexo = st.radio("Sexo", ["Mujer", "Hombre"], horizontal=True)
        frecuencia_cardiaca = st.number_input("Frecuencia cardíaca (lpm)", 30, 200, 75)
        presion_sistolica = st.number_input("Presión sistólica (mmHg)", 70, 250, 120)
    with c2:
        presion_diastolica = st.number_input("Presión diastólica (mmHg)", 40, 150, 80)
        saturacion_oxigeno = st.number_input("SatO₂ (%)", 70, 100, 98)
        temperatura = st.number_input("Temperatura (°C)", 35.0, 42.0, 36.5, step=0.1)

with tab2:
    c1, c2, c3 = st.columns(3)
    with c1:
        hipertension = st.selectbox("Hipertensión", ["No", "Sí"])
        diabetes = st.selectbox("Diabetes", ["No", "Sí"])
    with c2:
        colesterol_alto = st.selectbox("Colesterol alto", ["No", "Sí"])
        fumador = st.selectbox("Fumador activo", ["No", "Sí"])
    with c3:
        obesidad = st.selectbox("Obesidad (IMC>30)", ["No", "Sí"])
        antecedente_cardiaco = st.selectbox("Antecedente cardíaco familiar", ["No", "Sí"])

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        dolor_pecho = st.selectbox("Dolor torácico", ["No", "Sí"])
        if dolor_pecho == "Sí":
            dolor_opresivo = st.selectbox("Dolor opresivo", ["No", "Sí"])
            dolor_irradiado = st.selectbox("Irradiación a brazo/mandíbula", ["No", "Sí"])
        else:
            dolor_opresivo = "No"
            dolor_irradiado = "No"
        palpitaciones = st.selectbox("Palpitaciones", ["No", "Sí"])
    with c2:
        disnea = st.selectbox("Disnea (dificultad respirar)", ["No", "Sí"])
        sudoracion_fria = st.selectbox("Sudoración fría", ["No", "Sí"])
        tos = st.selectbox("Tos", ["No", "Sí"])
        if tos == "Sí":
            tos_productiva = st.selectbox("Tos productiva", ["No", "Sí"])
            if tos_productiva == "Sí":
                esputo_hemoptoico = st.selectbox("Esputo con sangre", ["No", "Sí"])
            else:
                esputo_hemoptoico = "No"
        else:
            tos_productiva = "No"
            esputo_hemoptoico = "No"

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        fiebre = st.selectbox("Fiebre (>38°C)", ["No", "Sí"])
        escalofrios = st.selectbox("Escalofríos", ["No", "Sí"])
        mareos = st.selectbox("Mareos", ["No", "Sí"])
        ansiedad = st.selectbox("Ansiedad subjetiva", ["No", "Leve", "Moderada", "Severa"])
        ataques_panico = st.selectbox("Ataques de pánico", ["No", "Sí"])
        insomnio = st.selectbox("Insomnio reciente", ["No", "Sí"])
    with c2:
        nauseas = st.selectbox("Náuseas", ["No", "Sí"])
        vomitos = st.selectbox("Vómitos", ["No", "Sí"])
        diarrea = st.selectbox("Diarrea", ["No", "Sí"])
        dolor_abdominal = st.selectbox("Dolor abdominal", ["No", "Sí"])
        fatiga = st.selectbox("Fatiga general", ["No", "Sí"])
        perdida_apetito = st.selectbox("Pérdida de apetito", ["No", "Sí"])


# ================= CONVERTIR A VALORES NUMÉRICOS =================
def s2b(x):
    return 1 if x == "Sí" else 0


def ans2int(x):
    return {"No": 0, "Leve": 1, "Moderada": 1, "Severa": 2}.get(x, 0)


input_dict = {
    "edad": edad,
    "sexo": 1 if sexo == "Hombre" else 0,
    "frecuencia_cardiaca": frecuencia_cardiaca,
    "presion_sistolica": presion_sistolica,
    "presion_diastolica": presion_diastolica,
    "saturacion_oxigeno": saturacion_oxigeno,
    "temperatura": temperatura,
    "hipertension": s2b(hipertension),
    "diabetes": s2b(diabetes),
    "colesterol_alto": s2b(colesterol_alto),
    "fumador": s2b(fumador),
    "obesidad": s2b(obesidad),
    "antecedente_cardiaco": s2b(antecedente_cardiaco),
    "dolor_pecho": s2b(dolor_pecho),
    "dolor_opresivo": s2b(dolor_opresivo),
    "dolor_irradiado": s2b(dolor_irradiado),
    "palpitaciones": s2b(palpitaciones),
    "disnea": s2b(disnea),
    "sudoracion_fria": s2b(sudoracion_fria),
    "tos": s2b(tos),
    "tos_productiva": s2b(tos_productiva),
    "esputo_hemoptoico": s2b(esputo_hemoptoico),
    "fiebre": s2b(fiebre),
    "escalofrios": s2b(escalofrios),
    "mareos": s2b(mareos),
    "ansiedad": ans2int(ansiedad),
    "ataques_panico": s2b(ataques_panico),
    "insomnio": s2b(insomnio),
    "nauseas": s2b(nauseas),
    "vomitos": s2b(vomitos),
    "diarrea": s2b(diarrea),
    "dolor_abdominal": s2b(dolor_abdominal),
    "fatiga": s2b(fatiga),
    "perdida_apetito": s2b(perdida_apetito),
}

# Reordenar según el orden original de features (importante)
input_df = pd.DataFrame([{col: input_dict[col] for col in features}])

st.write("")

# ================= PREDICCIÓN =================
if st.button("🔍 Realizar Diagnóstico Integral", width="stretch"):
    pred = model.predict(input_df)[0]
    probas = model.predict_proba(input_df)[0]
    resultados = pd.DataFrame(
        {"Enfermedad": model.classes_, "Probabilidad": (probas * 100).round(2)}
    ).sort_values("Probabilidad", ascending=False)

    info_map = {
        "infarto": ("Infarto agudo", "ALTA"),
        "neumonia": ("Neumonía", "MEDIA-ALTA"),
        "gripe": ("Gripe estacional", "BAJA"),
        "ansiedad": ("Trastorno de ansiedad", "MEDIA"),
        "gastroenteritis": ("Gastroenteritis", "MEDIA"),
    }
    nombre, urgencia = info_map.get(pred, (pred.capitalize(), "MEDIA"))
    prob_main = resultados.loc[resultados["Enfermedad"] == pred, "Probabilidad"].values[0]

    alertas = {
        "infarto": "🚨 ALERTA MÁXIMA: Posible infarto. Active código infarto.",
        "neumonia": "⚠️ Sospecha de neumonía. Solicite radiografía de tórax.",
        "gripe": "🦠 Manejo ambulatorio. Reposo e hidratación.",
        "ansiedad": "🧠 Derivar a salud mental. Descartar causa orgánica.",
        "gastroenteritis": "🤢 Evaluar hidratación. Evitar antieméticos si no es necesario.",
    }
    recomendacion = alertas.get(pred, "Consulta médica presencial")

    st.markdown(
        f"""
<div class="resultado" role="status">
  <p class="detalle">Diagnóstico más probable</p>
  <p class="nombre">{nombre}</p>
  <p class="codigo">Código: {str(pred).upper()}</p>
  <div class="cifras">
    <div><p class="etiqueta">Urgencia</p><p class="valor">{urgencia.capitalize()}</p></div>
    <div><p class="etiqueta">Confianza</p><p class="valor">{prob_main:.1f}%</p></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Gráfico de probabilidades
    colores = ["#e8622c" if e == pred else "#4a4137" for e in resultados["Enfermedad"]]
    fig = go.Figure(
        go.Bar(
            x=resultados["Probabilidad"],
            y=resultados["Enfermedad"],
            orientation="h",
            marker=dict(color=colores),
            text=resultados["Probabilidad"].apply(lambda x: f"{x:.1f}%"),
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=0, r=40, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#ede6dd", family="Hanken Grotesk, sans-serif"),
        xaxis=dict(title="Probabilidad (%)", range=[0, 110], gridcolor="#2e2822", zeroline=False),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        f'<div class="recomendacion"><strong>Recomendación:</strong> {recomendacion}</div>'
        '<p class="aviso">Herramienta de apoyo con datos sintéticos. El diagnóstico definitivo lo realiza un médico.</p>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<p class="aviso" style="text-align:center;margin-top:3rem;">'
    "Yeison Eduardo Escobar Preciado<br>Análisis y Desarrollo de Software</p>",
    unsafe_allow_html=True,
)

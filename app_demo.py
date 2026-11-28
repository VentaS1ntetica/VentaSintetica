"""Formulario de la demostración: carga el modelo ya entrenado, pide N ventas
(opcionalmente de una categoría) y descarga el CSV.

  streamlit run app_demo.py
"""
import streamlit as st

import comun as c

st.set_page_config(page_title="Ventas sintéticas - Comercial Andina", layout="wide")
st.title("Generador de ventas sintéticas · Comercial Andina")
st.caption("CTGAN (ISIA-119 · Grupo 2). Los datos generados son sintéticos y solo sirven para pruebas del sistema.")


@st.cache_resource(show_spinner="Cargando modelo entrenado...")
def modelo_en_memoria():
    return c.cargar_modelo()


try:
    modelo, meta = modelo_en_memoria()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

col1, col2, col3 = st.columns(3)
n = col1.number_input("Cantidad de ventas", min_value=1, max_value=20000, value=500, step=100)
categoria = col2.selectbox("Categoría", ["Todas"] + meta["categorias"])
semilla = col3.number_input("Semilla (repite el mismo archivo)", min_value=0, value=c.SEMILLA, step=1)

if st.button("Generar ventas", type="primary"):
    df, info = c.generar_ventas(modelo, meta, int(n), None if categoria == "Todas" else categoria, int(semilla))
    st.success(f"{info['entregadas']} ventas generadas en {info['segundos']:.2f} s · "
               f"válidas directo de CTGAN: {info['tasa_validez_cruda']:.1%}")
    if info["entregadas"] < n:
        st.warning("No se alcanzó la cantidad pedida con filas válidas. Entrena más épocas o pide menos filas.")
    st.dataframe(df.head(50), use_container_width=True)
    st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="ventas_sinteticas.csv", mime="text/csv")

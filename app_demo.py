"""Demo: genera ventas sintéticas con CTGAN o TVAE y las enfrenta en un duelo de métricas.

  streamlit run app_demo.py
"""
import html

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import gaussian_kde

import comun as c
import metricas as mt
import metricas_texto as mtx

st.set_page_config(page_title="CTGAN vs TVAE · Ventas sintéticas", layout="wide")

AZUL, NARANJA, GRIS = "#4F6D9A", "#B5835A", "#A3A9B3"
COLOR = {"Real": GRIS, "CTGAN": AZUL, "TVAE": NARANJA}
MODELOS = ["CTGAN", "TVAE"]
TIPO = {"CTGAN": "Red generativa adversarial", "TVAE": "Autoencoder variacional"}

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {{ --azul:{AZUL}; --naranja:{NARANJA}; --gris:{GRIS}; --tinta:#111827; --suave:#6B7280; --borde:#E5E7EB; }}
html, body, p, label, h1, h2, h3, h4, input, button, textarea, [data-testid="stMarkdownContainer"] {{ font-family:'Inter', system-ui, sans-serif; }}
.stApp {{ background:#F3F4F6; }}
.block-container {{ max-width:1180px; padding-top:1.6rem; }}
[data-testid="stHeaderActionElements"] {{ display:none; }}

/* barra superior */
.barra-top {{ display:flex; align-items:center; gap:14px; margin-bottom:18px; }}
.logo {{ width:44px; height:44px; border-radius:12px; display:grid; place-items:center; color:#fff; font-weight:800;
         font-size:15px; background:var(--tinta); }}
.barra-top .app {{ font-size:22px; font-weight:800; letter-spacing:-.02em; color:var(--tinta); line-height:1.2; }}
.barra-top span {{ font-size:13px; color:var(--suave); }}

/* pestañas tipo selector */
[role="tablist"] {{ background:#E5E7EB; border-radius:12px; padding:4px; gap:4px; width:fit-content; margin-bottom:6px; }}
.react-aria-SelectionIndicator, [role="tablist"]::after, [role="tablist"]::before, [data-testid="stTab"]::after, [data-testid="stTab"]::before {{ display:none !important; }}
[data-testid="stTab"] {{ border-radius:9px; padding:8px 18px !important; height:auto; border:0 !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background:#fff; box-shadow:0 1px 3px rgba(0,0,0,.12); }}
[data-testid="stTab"] p {{ font-weight:600; font-size:14px; }}

/* tarjetas (contenedores con key "card...") */
[class*="st-key-card"] {{ background:#fff; border:1px solid var(--borde); border-radius:16px; padding:20px 22px;
                          box-shadow:0 1px 2px rgba(16,24,40,.04); }}
.tarjeta {{ background:#fff; border:1px solid var(--borde); border-radius:16px; padding:18px 20px; margin-bottom:16px;
            box-shadow:0 1px 2px rgba(16,24,40,.04); }}
.titulo {{ font-size:13px; font-weight:700; color:var(--tinta); margin:0 0 14px; display:flex; align-items:center; gap:8px; }}
.titulo i {{ display:none; }}
.tarjeta.vacio {{ text-align:center; color:var(--suave); padding:44px 20px; border-style:dashed; background:transparent; box-shadow:none; margin-top:18px; }}
.cab-duelo {{ display:grid; grid-template-columns:1fr auto 1fr; align-items:center; margin-bottom:8px; }}
.cab-duelo b {{ font-size:13px; font-weight:700; color:var(--tinta); }}
.cab-duelo span {{ font-size:11px; font-weight:600; letter-spacing:.04em; color:var(--suave); }}
.cab-duelo span:last-child {{ text-align:right; }}
.pt {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin:0 6px; vertical-align:1px; }}
.lado .nom .pt {{ width:12px; height:12px; vertical-align:4px; margin:0 10px 0 0; }}
.lado.TVAE .nom {{ display:flex; flex-direction:row-reverse; justify-content:flex-start; align-items:center; gap:10px; }}
.lado.TVAE .nom .pt {{ margin:0; vertical-align:0; }}
.pt.CTGAN {{ background:var(--azul); }} .pt.TVAE {{ background:var(--naranja); }}

/* marcador */
.marcador {{ display:grid; grid-template-columns:1fr auto 1fr; align-items:stretch; gap:0; background:#fff;
             border:1px solid var(--borde); border-radius:20px; overflow:hidden; margin:18px 0 16px;
             box-shadow:0 4px 16px rgba(16,24,40,.06); }}
.lado {{ padding:26px 30px; position:relative; }}
.lado.CTGAN {{ }}
.lado.TVAE {{ text-align:right; }}
.lado .nom {{ font-size:28px; font-weight:800; letter-spacing:-.02em; }}
.lado .nom {{ color:var(--tinta); }}
.lado .tipo {{ font-size:13px; color:var(--suave); margin-top:2px; }}
.lado .num {{ font-size:64px; font-weight:800; line-height:1; margin-top:18px; color:var(--tinta);
              font-variant-numeric:tabular-nums; }}
.lado .lbl {{ font-size:13px; color:var(--suave); margin-top:6px; }}
.corona {{ position:absolute; top:22px; font-size:11px; font-weight:700; padding:4px 10px; border-radius:999px; color:#fff; }}
.lado.CTGAN .corona {{ background:var(--azul); }} .lado.TVAE .corona {{ background:var(--naranja); }} .lado.CTGAN .corona {{ right:24px; }} .lado.TVAE .corona {{ left:24px; }}
.vs {{ display:grid; place-items:center; padding:0 6px; border-left:1px solid var(--borde); border-right:1px solid var(--borde);
       background:#F9FAFB; }}
.vs b {{ width:52px; height:52px; border-radius:50%; background:var(--tinta); color:#fff; display:grid; place-items:center;
         font-weight:800; font-size:15px; }}
.reparto {{ grid-column:1 / -1; display:flex; height:6px; }}
.reparto span:nth-child(1) {{ background:var(--azul); }} .reparto span:nth-child(2) {{ background:#E5E7EB; }}
.reparto span:nth-child(3) {{ background:var(--naranja); }}

/* filas del duelo */
.fila {{ display:grid; grid-template-columns:76px 1fr 128px 1fr 76px; align-items:center; gap:10px; padding:9px 0;
         border-top:1px solid #F3F4F6; }}
.fila:first-of-type {{ border-top:0; }}
.val {{ font-size:14px; font-weight:500; color:var(--suave); font-variant-numeric:tabular-nums; white-space:nowrap; }}
.val.izq {{ text-align:right; }}
.val.gana {{ color:var(--tinta); font-weight:700; }}
.pista {{ height:10px; background:#F3F4F6; border-radius:999px; display:flex; overflow:hidden; }}
.pista.izq {{ justify-content:flex-end; }}
.pista span {{ height:100%; border-radius:999px; background:#E2E5EA; }}

.pista.izq span.gana {{ background:var(--azul); }} .pista.der span.gana {{ background:var(--naranja); }}
.nombre {{ text-align:center; font-size:13px; font-weight:600; color:var(--tinta); line-height:1.25; }}
.nombre small {{ display:block; font-size:11px; font-weight:500; color:var(--gris); margin-top:2px; }}
.ok {{ display:inline-grid; place-items:center; width:16px; height:16px; border-radius:50%; font-size:10px; color:#fff;
       margin:0 5px; vertical-align:1px; }}
.ok.CTGAN {{ background:var(--azul); }} .ok.TVAE {{ background:var(--naranja); }}

/* cifras de generación */
.cifras {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin:16px 0; }}
.cifra {{ background:#fff; border:1px solid var(--borde); border-radius:14px; padding:16px 18px; }}
.cifra b {{ display:block; font-size:26px; font-weight:800; color:var(--tinta); font-variant-numeric:tabular-nums; }}
.cifra span {{ font-size:12px; color:var(--suave); }}

/* glosario */
.glosa {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:14px; }}
.glosa div {{ background:#fff; border:1px solid var(--borde); border-radius:14px; padding:16px; }}
.glosa b {{ font-size:14px; color:var(--tinta); }}
.glosa em {{ font-style:normal; font-size:11px; font-weight:600; color:var(--suave); background:#F3F4F6; border-radius:999px;
             padding:2px 8px; margin-left:6px; }}
.glosa p {{ font-size:13px; color:var(--suave); margin:8px 0 0; line-height:1.45; }}

.frase span {{ display:inline-block; margin-right:10px; white-space:nowrap; }}
.frase {{ font:12px/1.7 ui-monospace, Menlo, Consolas, monospace; background:#F9FAFB; border-radius:10px; padding:10px 12px;
          margin-bottom:8px; border:1px solid var(--borde); color:#374151; }}

@media (max-width:760px) {{
  .marcador {{ grid-template-columns:1fr auto 1fr; }} .lado {{ padding:18px 14px; }} .lado .num {{ font-size:42px; }}
  .lado .nom {{ font-size:20px; }} .corona {{ display:none; }}
  .fila {{ grid-template-columns:48px 1fr 92px 1fr 48px; gap:6px; }} .cifras {{ grid-template-columns:repeat(2, 1fr); }}
}}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="barra-top"><div class="logo">vs</div><div><div class="app">Ventas sintéticas</div>'
            '<span>Comercial Andina · ISIA-119 Grupo 2</span></div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Carga
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelos…")
def cargar():
    ctgan, meta = c.cargar_modelo()
    return {"CTGAN": ctgan, "TVAE": c.cargar_tvae()}, meta


@st.cache_data(show_spinner=False)
def datos_reales():
    train = c.de_modelo(c.a_modelo(pd.read_csv(c.DATA / "train.csv")))
    test = c.de_modelo(c.a_modelo(pd.read_csv(c.DATA / "test.csv")))
    return train, test


try:
    modelos, meta = cargar()
    train, test = datos_reales()
except FileNotFoundError as e:
    st.error(f"{e}. La demo necesita los modelos entrenados y data/train.csv, data/test.csv.")
    st.stop()


def html_(s: str):
    st.markdown(s, unsafe_allow_html=True)


def tema(chart):
    return (chart.configure(font="Inter", background="#FFFFFF").configure_view(stroke=None)
            .configure_axis(labelColor="#6B7280", titleColor="#6B7280", gridColor="#F1F2F4", domain=False,
                            tickColor="#E5E7EB", labelFontSize=11, titleFontSize=11, titleFontWeight=500)
            .configure_legend(orient="top", title=None, labelFontSize=12, symbolType="circle", labelColor="#374151"))


ESCALA = alt.Scale(domain=list(COLOR), range=list(COLOR.values()))

tab_duelo, tab_gen, tab_glosa = st.tabs(["Duelo", "Generar ventas", "Métricas"])

# ----------------------------------------------------------------------------
# Duelo
# ----------------------------------------------------------------------------
# grupo -> [(clave, nombre, criterio, formato)]; criterio: max | min | uno (cerca de 1) | real (cerca de lo real)
GRUPOS = {
    "Validez y utilidad": [
        ("cumple_todas_las_reglas_%", "Cumple reglas", "max", "{:.1f}%"),
        ("TSTR F1 categoría ↑", "TSTR · F1", "max", "{:.3f}"),
        ("TSTR R² log(precio) ↑", "TSTR · R²", "max", "{:.3f}"),
    ],
    "Fidelidad": [
        ("KS precio por categoría ↓", "KS precio", "min", "{:.3f}"),
        ("Error rel. precio mediano/subcat. ↓", "Error precio", "min", "{:.1%}"),
        ("TVD marginales (7 col.) ↓", "TVD columnas", "min", "{:.3f}"),
        ("TVD relaciones entre pares (21) ↓", "TVD pares", "min", "{:.3f}"),
    ],
    "Texto · BLEU / ROUGE": [
        ("BLEU-4 ↑", "BLEU-4", "max", "{:.3f}"),
        ("ROUGE-2 ↑", "ROUGE-2", "max", "{:.3f}"),
        ("ROUGE-L ↑ (1 = copia)", "ROUGE-L", "real", "{:.3f}"),
        ("Distinct-4 (≈ real ideal)", "Distinct-4", "real", "{:.3f}"),
    ],
    "Rubro y privacidad": [
        ("Recall términos del rubro ↑", "Recall términos", "max", "{:.1%}"),
        ("Términos inventados_% ↓", "Inventados", "min", "{:.2f}%"),
        ("DCR ratio (≈1 ideal; ≪1 memoriza)", "Privacidad · DCR", "uno", "{:.3f}"),
    ],
}


@st.cache_data(show_spinner=False, max_entries=8)
def comparar(n: int, semilla: int):
    out, validez = {}, {}
    reales = train.sample(n, random_state=semilla).reset_index(drop=True)
    for nombre, modelo in modelos.items():
        df, _ = c.generar_ventas(modelo, meta, n, None, semilla)
        crudo = c.de_modelo(modelo.sample(n))                     # sin filtro, para medir validez real
        out[nombre] = c.de_modelo(c.a_modelo(df))
        validez[nombre] = 100 * c.reglas(crudo, meta)["todas"].mean()
    datasets = {"Real": reales, **out}
    res = {}
    for nombre, df in datasets.items():
        m = {**mt.metricas(df, test, train, meta), **mtx.metricas_texto(df, test, train)}
        if nombre in validez:
            m["cumple_todas_las_reglas_%"] = validez[nombre]
        res[nombre] = m
    return datasets, res


def bondad(v, criterio, ref):
    """Puntaje 'más alto = mejor' para dibujar las barras."""
    if criterio == "max":
        return max(v, 0.0)
    if criterio == "min":
        return 1 / (v + 1e-3)
    objetivo = 1.0 if criterio == "uno" else ref
    return 1 / (abs(v - objetivo) + 0.02 * max(abs(objetivo), 1e-3))


def fila_duelo(clave, nombre, criterio, fmt, res):
    a, b, ref = res["CTGAN"][clave], res["TVAE"][clave], res["Real"][clave]
    ga, gb = bondad(a, criterio, ref), bondad(b, criterio, ref)
    empate = abs(ga - gb) <= 1e-3 * max(ga, gb, 1e-9)
    gana = None if empate else ("CTGAN" if ga > gb else "TVAE")
    tope = max(ga, gb, 1e-9)
    wa, wb = max(4, 100 * ga / tope), max(4, 100 * gb / tope)
    ok = lambda m: f'<span class="ok {m}">✓</span>' if gana == m else ""
    cg = lambda m: "gana" if gana == m else ""
    return gana, (f'<div class="fila"><div class="val izq {cg("CTGAN")}">{ok("CTGAN")}{fmt.format(a)}</div>'
                  f'<div class="pista izq"><span class="{cg("CTGAN")}" style="width:{wa:.0f}%"></span></div>'
                  f'<div class="nombre">{html.escape(nombre)}<small>{"ideal 1" if criterio == "uno" else "real " + fmt.format(ref)}</small></div>'
                  f'<div class="pista der"><span class="{cg("TVAE")}" style="width:{wb:.0f}%"></span></div>'
                  f'<div class="val {cg("TVAE")}">{fmt.format(b)}{ok("TVAE")}</div></div>')


with tab_duelo:
    with st.container(key="card_ctrl_duelo"):
        c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
        n_cmp = c1.number_input("Ventas por modelo", 500, 5000, 2000, 500)
        sem_cmp = c2.number_input("Semilla", 0, value=c.SEMILLA, step=1, key="sem_cmp")
        params_cmp = (int(n_cmp), int(sem_cmp))
        if c3.button("Iniciar duelo", type="primary", width="stretch"):
            with st.spinner("Generando y midiendo (unos 20 s)…"):
                st.session_state["cmp"] = (params_cmp, comparar(*params_cmp))

    # Solo se muestran resultados del duelo que el usuario lanzó con los valores actuales
    guardado = st.session_state.get("cmp")
    if guardado is None or guardado[0] != params_cmp:
        html_('<div class="tarjeta vacio">Elige la cantidad de ventas y la semilla, y pulsa '
              '<b>Iniciar duelo</b> para generar con los dos modelos y comparar sus métricas.</div>')
    else:
        datasets, res = guardado[1]
        filas, cuenta = {}, {"CTGAN": 0, "TVAE": 0, None: 0}
        for grupo, items in GRUPOS.items():
            filas[grupo] = []
            for item in items:
                g, h = fila_duelo(*item, res)
                cuenta[g] += 1
                filas[grupo].append(h)
        total = sum(cuenta.values())
        lider = max(MODELOS, key=lambda m: cuenta[m]) if cuenta["CTGAN"] != cuenta["TVAE"] else None

        def lado(m):
            corona = '<span class="corona">GANADOR</span>' if m == lider else ""
            return (f'<div class="lado {m}">{corona}<div class="nom"><i class="pt {m}"></i>{m}</div><div class="tipo">{TIPO[m]}</div>'
                    f'<div class="num">{cuenta[m]}</div><div class="lbl">de {total} métricas ganadas</div></div>')

        html_(f'<div class="marcador">{lado("CTGAN")}<div class="vs"><b>VS</b></div>{lado("TVAE")}'
              f'<div class="reparto"><span style="width:{100 * cuenta["CTGAN"] / total}%"></span>'
              f'<span style="width:{100 * cuenta[None] / total}%"></span>'
              f'<span style="width:{100 * cuenta["TVAE"] / total}%"></span></div></div>')

        izq, der = st.columns(2, gap="medium")
        for i, (grupo, hs) in enumerate(filas.items()):
            (izq if i % 2 == 0 else der).markdown(
                f'<div class="tarjeta"><div class="cab-duelo"><span><i class="pt CTGAN"></i>CTGAN</span><b>{grupo}</b><span>TVAE<i class="pt TVAE"></i></span></div>'
                + "".join(hs) + "</div>", unsafe_allow_html=True)

        g1, g2 = st.columns(2, gap="medium")
        with g1, st.container(key="card_sub"):
            html_('<div class="titulo"><i></i>Ventas por subcategoría</div>')
            prop = pd.concat([d["subcategoria"].value_counts(normalize=True).rename("p").reset_index().assign(dataset=k)
                              for k, d in datasets.items()])
            orden = datasets["Real"]["subcategoria"].value_counts().index.tolist()
            st.altair_chart(tema(alt.Chart(prop).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("subcategoria:N", sort=orden, title=None),
                yOffset=alt.YOffset("dataset:N", sort=list(COLOR)),
                x=alt.X("p:Q", title=None, axis=alt.Axis(format="%")),
                color=alt.Color("dataset:N", scale=ESCALA),
                tooltip=["dataset", "subcategoria", alt.Tooltip("p:Q", format=".1%")],
            ).properties(height=440)), width="stretch")
        with g2, st.container(key="card_precio"):
            html_('<div class="titulo"><i></i>Distribución del precio</div>')
            malla = np.linspace(np.log10(0.5), np.log10(5000), 240)
            dens = pd.concat([pd.DataFrame({"precio": 10 ** malla, "densidad": gaussian_kde(
                np.log10(d["precio_unitario"].clip(lower=0.5)), bw_method=0.12)(malla), "dataset": k})
                for k, d in datasets.items()])
            base = alt.Chart(dens).encode(
                x=alt.X("precio:Q", scale=alt.Scale(type="log"), title="precio unitario ($, escala log)",
                        axis=alt.Axis(grid=False, values=[1, 10, 100, 1000])),
                y=alt.Y("densidad:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)))
            linea = base.mark_line(strokeWidth=2.6, interpolate="monotone").encode(
                color=alt.Color("dataset:N", scale=ESCALA),
                strokeDash=alt.condition(alt.datum.dataset == "Real", alt.value([5, 4]), alt.value([1, 0])))
            st.altair_chart(tema(linea
                                 .properties(height=440)), width="stretch")

        with st.container(key="card_frases"):
            html_('<div class="titulo"><i></i>Una venta convertida en texto · lo que comparan BLEU y ROUGE</div>')
            cortes = mtx.cortes_precio(train)
            for col, (k, d) in zip(st.columns(3, gap="small"), datasets.items()):
                with col:
                    html_("".join(f'<div class="frase" style="--c:{COLOR[k]}"><b>{k}</b><br>'
                                  + "".join(f"<span>{html.escape(t)}</span>" for t in fila) + "</div>"
                                  for fila in mtx.tokens(d.head(2), cortes)))
            d1, d2, d3 = st.columns(3)
            for col, (k, d) in zip((d1, d2, d3), datasets.items()):
                col.download_button(f"Descargar {k}", d.to_csv(index=False).encode("utf-8-sig"),
                                    file_name=f"duelo_{k.lower()}.csv", mime="text/csv", width="stretch")

# ----------------------------------------------------------------------------
# Generar
# ----------------------------------------------------------------------------
with tab_gen:
    with st.container(key="card_ctrl_gen"):
        c1, c2, c3, c4, c5 = st.columns([1, 1, 1.3, 1, 1], vertical_alignment="bottom")
        modelo_sel = c1.selectbox("Modelo", MODELOS, index=1)
        n = c2.number_input("Ventas", 1, 20000, 500, 100)
        categoria = c3.selectbox("Categoría", ["Todas"] + meta["categorias"])
        semilla = c4.number_input("Semilla", 0, value=c.SEMILLA, step=1)
        params_gen = (modelo_sel, int(n), categoria, int(semilla))
        if c5.button("Generar", type="primary", width="stretch"):
            with st.spinner(f"Generando con {modelo_sel}…"):
                df, info = c.generar_ventas(modelos[modelo_sel], meta, int(n),
                                            None if categoria == "Todas" else categoria, int(semilla))
            st.session_state["gen"] = (params_gen, df, info)

    guardado = st.session_state.get("gen")
    if guardado is None or guardado[0] != params_gen:
        html_('<div class="tarjeta vacio">Elige el modelo, la cantidad, la categoría y la semilla, y pulsa '
              '<b>Generar</b>.</div>')
    else:
        (modelo_sel, pedidas, _, _), df, info = guardado
        col = COLOR[modelo_sel]
        cifras = [("ventas generadas", f"{info['entregadas']:,}"), ("segundos", f"{info['segundos']:.2f}"),
                  ("válidas sin filtrar", f"{info['tasa_validez_cruda']:.1%}"),
                  ("subtotal total", f"${df['subtotal'].sum():,.0f}")]
        html_('<div class="cifras">' + "".join(f'<div class="cifra" style="--c:{col}"><b>{v}</b><span>{k}</span></div>'
                                               for k, v in cifras) + "</div>")
        if info["entregadas"] < pedidas:
            st.warning(f"Solo se obtuvieron {info['entregadas']} de {pedidas} ventas válidas.")
        with st.container(key="card_tabla"):
            st.dataframe(df.head(200), width="stretch", hide_index=True, height=420,
                         column_config={"precio_unitario": st.column_config.NumberColumn("precio", format="$%.2f"),
                                        "subtotal": st.column_config.NumberColumn(format="$%.2f")})
            st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8-sig"),
                               file_name=f"ventas_{modelo_sel.lower()}.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
GLOSARIO = [
    ("Cumple reglas", "validez", "Filas que salen válidas del modelo, antes de filtrar."),
    ("TSTR · F1 / R²", "utilidad", "Un modelo entrenado solo con el sintético, probado con ventas reales."),
    ("DCR", "privacidad", "≈ 1 no memoriza · 0 copia filas del historial."),
    ("KS / TVD", "fidelidad", "Diferencia de distribuciones del precio y de las proporciones."),
    ("BLEU-4", "texto", "¿Lo generado existe en ventas reales? (precisión)"),
    ("ROUGE-2 / ROUGE-L", "texto", "¿Cuánto de lo real se reproduce? · parecido a la venta real más cercana."),
    ("Distinct-4", "texto", "Variedad. Lo ideal es parecerse a lo real, no ser más alto."),
    ("Recall de términos", "rubro", "Como el clinical term recall: combinaciones del negocio que aparecen."),
    ("Inventados", "rubro", "Filas con combinaciones que nunca existieron."),
]
with tab_glosa:
    html_('<div class="glosa">' + "".join(f"<div><b>{a}</b><em>{b}</em><p>{html.escape(c_)}</p></div>"
                                          for a, b, c_ in GLOSARIO) + "</div>")

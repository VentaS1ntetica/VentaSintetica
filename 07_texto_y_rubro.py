"""Métricas de texto (BLEU / ROUGE), recall de términos del rubro y adaptador de reparación.

Responde a tres observaciones de la revisión:
  1. "Comparar el dataset como cadenas de texto con ROUGE y BLEU"
     -> cada venta se escribe como frase y se compara con las ventas reales (metricas_texto.py).
  2. "Medir con métricas propias del rubro (clinical term recall, technical wording recall)"
     -> recall de términos del negocio de ventas y % de términos inventados.
  3. "Un adaptador que mejore la data, y comparar el dataset generado con otro"
     -> Adaptador (generadores.py) que repara filas en vez de descartarlas, comparado con la
        salida cruda y con el filtro; la utilidad se mide con TSTR (entrenar con el sintético y
        evaluar con ventas reales) frente a entrenar con ventas reales (copia de filas reales).

  python 07_texto_y_rubro.py                 # ≈1 min; usa los modelos ya entrenados
  python 07_texto_y_rubro.py --semillas 5

Salidas: salida/texto_rubro_resultados.csv, salida/texto_rubro_desviacion.csv, salida/grafico_texto_rubro.png
"""
import argparse
import json

import pandas as pd

import comun as c
import generadores as g
import metricas as mt
import metricas_texto as mtx

# Métricas que se muestran en el resumen y en el gráfico: (columna, ¿mayor es mejor?)
RESUMEN = [
    ("BLEU-4 ↑", True), ("ROUGE-2 ↑", True), ("ROUGE-L ↑ (1 = copia)", True), ("Distinct-4 (≈ real ideal)", None),
    ("Recall términos del rubro ↑", True), ("Términos inventados_% ↓", False),
    ("cumple_todas_las_reglas_%", True), ("TSTR F1 categoría ↑", True), ("TSTR R² log(precio) ↑", True),
    ("DCR ratio (≈1 ideal; ≪1 memoriza)", None), ("Filas reparadas por el adaptador_%", None),
]


def grafico(media: pd.DataFrame, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    claves = [k for k, _ in RESUMEN[:9]]
    modelos = list(media.columns)

    def color(m):
        if m.startswith(("Base", "Copia")):
            return "#d4a017" if m.startswith("Copia") else "#9aa3ad"
        return "#0b3d91" if "adaptador" in m else ("#2a6fdb" if "filtro" in m else "#8fb3ee")

    fig, axes = plt.subplots(3, 3, figsize=(14, 3 + 0.6 * len(modelos)))
    for ax, (col, mayor) in zip(axes.flat, RESUMEN[:9]):
        y = media.loc[col].to_numpy(float)
        ax.barh(range(len(modelos)), y, color=[color(m) for m in modelos], height=0.65)
        ax.set_yticks(range(len(modelos)), modelos if ax in axes[:, 0] else [""] * len(modelos), fontsize=8)
        ax.invert_yaxis()
        ax.set_title(col.replace(" ↑", "").replace(" ↓", "").replace(" (≈ real ideal)", "") + {True: " (más es mejor)", False: " (menos es mejor)"}.get(mayor, " (cerca de lo real es mejor)"),
                     fontsize=9, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Métricas de texto, del rubro y utilidad · dorado = filas reales (techo) · gris = sin IA\n"
                 "azul claro = salida cruda · azul = con filtro · azul oscuro = con adaptador",
                 fontsize=11, x=0.01, ha="left")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="Filas por modelo (por defecto, tamaño del test)")
    ap.add_argument("--semillas", type=int, default=3)
    a = ap.parse_args()

    meta = json.loads(c.RUTA_META.read_text(encoding="utf-8"))
    train_ref = pd.read_csv(c.DATA / "train.csv")
    test_ref = pd.read_csv(c.DATA / "test.csv")
    train = c.de_modelo(c.a_modelo(train_ref))
    test = c.de_modelo(c.a_modelo(test_ref))
    n = a.n or len(test)

    print("Ejemplo de ventas reales escritas como frases (así las ven BLEU y ROUGE):")
    for f in mtx.frases(test.head(3), mtx.cortes_precio(train)):
        print("  ", f)

    copula = g.CopulaGaussiana().fit(train)
    tvae = g.TVAEGen(batch=meta.get("batch", 500)).fit(train_ref)
    ctgan = g.CTGANGen().fit()
    gens = [g.CopiaReal().fit(train), g.BaseIndependiente().fit(train), g.BaseJerarquica().fit(train),
            copula, g.ConFiltro(copula, meta), g.Adaptador(copula, meta, train),
            tvae, g.ConFiltro(tvae, meta), g.Adaptador(tvae, meta, train),
            ctgan, g.ConFiltro(ctgan, meta), g.Adaptador(ctgan, meta, train)]

    filas = {}
    for gen in gens:
        corridas = []
        for k in range(a.semillas):
            df = gen.sample(n, c.SEMILLA + k)
            m = {**mtx.metricas_texto(df, test, train), **mt.metricas(df, test, train, meta)}
            m["Filas reparadas por el adaptador_%"] = 100 * getattr(gen, "reparadas", 0.0)
            corridas.append(m)
        filas[gen.nombre] = pd.DataFrame(corridas)
        u = corridas[-1]
        print(f"{gen.nombre:34s} BLEU-4 {u['BLEU-4 ↑']:.3f}  ROUGE-2 {u['ROUGE-2 ↑']:.3f}  "
              f"recall rubro {u['Recall términos del rubro ↑']:.3f}  inventados {u['Términos inventados_% ↓']:5.1f} %")

    media = pd.DataFrame({k: v.mean() for k, v in filas.items()})
    desv = pd.DataFrame({k: v.std(ddof=0) for k, v in filas.items()})
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    print(f"\n=== RESUMEN (n={n} filas, media de {a.semillas} semillas; ↑ mayor es mejor, ↓ menor es mejor) ===")
    print(media.loc[[k for k, _ in RESUMEN]].T.to_string())
    print("\n=== DETALLE: recall y términos inventados por familia de términos del rubro ===")
    print(media.loc[[i for i in media.index if i.startswith("  recall") or i.startswith("  inventados")]].T.to_string())

    media.to_csv(c.SALIDA / "texto_rubro_resultados.csv", encoding="utf-8-sig")
    desv.to_csv(c.SALIDA / "texto_rubro_desviacion.csv", encoding="utf-8-sig")
    try:
        grafico(media, c.SALIDA / "grafico_texto_rubro.png")
        print("\nGráfico -> salida/grafico_texto_rubro.png")
    except ImportError:
        print("(matplotlib no instalado: se omite el gráfico)")


if __name__ == "__main__":
    main()

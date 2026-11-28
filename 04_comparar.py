"""Compara familias de modelos generativos con el mismo conjunto de evaluación y las mismas métricas.

  python 04_comparar.py                         # usa CTGAN ya entrenado; entrena TVAE si no existe
  python 04_comparar.py --reentrenar-tvae --epocas-tvae 300
  python 04_comparar.py --semillas 5            # más repeticiones = barras de error más fiables

Requiere haber ejecutado 01_entrenar.py (crea data/train.csv, data/test.csv y el modelo CTGAN).
Salidas: salida/comparacion_modelos.csv, salida/comparacion_desviacion.csv, salida/grafico_comparacion.png
"""
import argparse
import json
import time

import pandas as pd

import comun as c
import generadores as g
import metricas as mt

# Métricas que van al gráfico resumen: (columna, título, ¿mayor es mejor?)
CLAVE = [
    ("cumple_todas_las_reglas_%", "Cumple todas las reglas (%)", True),
    ("TVD relaciones entre pares (21) ↓", "TVD entre pares de columnas", False),
    ("KS precio por categoría ↓", "KS del precio por categoría", False),
    ("TSTR F1 categoría ↑", "TSTR: F1 al predecir categoría", True),
    ("TSTR R² log(precio) ↑", "TSTR: R² al predecir precio", True),
    ("DCR ratio (≈1 ideal; ≪1 memoriza)", "DCR ratio (1 = no memoriza)", None),
]


def grafico(media: pd.DataFrame, desv: pd.DataFrame, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modelos = list(media.columns)
    def color(m):
        if m.startswith(("Base", "Copia")):
            return "#9aa3ad"                       # sin IA
        return "#0b3d91" if "estratificado" in m else ("#2a6fdb" if "filtro" in m else "#8fb3ee")
    colores = [color(m) for m in modelos]
    colores = ["#d4a017" if m == "Copia de filas reales" else col for m, col in zip(modelos, colores)]

    fig, axes = plt.subplots(2, 3, figsize=(14, 2.2 + 0.42 * len(modelos)))
    for ax, (col, titulo, mayor) in zip(axes.flat, CLAVE):
        y = media.loc[col].to_numpy(float)
        e = desv.loc[col].to_numpy(float) if col in desv.index else None
        ax.barh(range(len(modelos)), y, xerr=e, color=colores, height=0.65, capsize=2)
        ax.set_yticks(range(len(modelos)), modelos if ax in axes[:, 0] else [""] * len(modelos), fontsize=9)
        ax.invert_yaxis()
        flecha = " (más es mejor)" if mayor else (" (menos es mejor)" if mayor is False else "")
        ax.set_title(titulo + flecha, fontsize=10, loc="left")
        if mayor is None:
            ax.axvline(1, color="#444", lw=1, ls="--")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Comparación de generadores · gris = sin IA · dorado = filas reales copiadas (solo referencia)\n"
                 "azul claro = salida cruda · azul = con filtro · azul oscuro = estratificado + filtro",
                 fontsize=11, x=0.01, ha="left")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="Filas por modelo (por defecto, tamaño del test)")
    ap.add_argument("--semillas", type=int, default=3, help="Repeticiones de muestreo por modelo")
    ap.add_argument("--epocas-tvae", type=int, default=300)
    ap.add_argument("--reentrenar-tvae", action="store_true")
    a = ap.parse_args()

    meta = json.loads(c.RUTA_META.read_text(encoding="utf-8"))
    train_ref = pd.read_csv(c.DATA / "train.csv")
    test_ref = pd.read_csv(c.DATA / "test.csv")
    train = c.de_modelo(c.a_modelo(train_ref))
    test = c.de_modelo(c.a_modelo(test_ref))
    n = a.n or len(test)

    copula = g.CopulaGaussiana().fit(train)
    tvae = g.TVAEGen(epocas=a.epocas_tvae, batch=meta.get("batch", 500), reentrenar=a.reentrenar_tvae).fit(train_ref)
    ctgan = g.CTGANGen().fit()
    tiempos = {"Cópula gaussiana": 0.0, "TVAE": tvae.segundos, "CTGAN": meta.get("segundos_entrenamiento")}

    # Salida CRUDA (lo que aprendió cada modelo) y salida ENTREGADA (con filtro / estratificada)
    gens = [g.CopiaReal().fit(train), g.BaseIndependiente().fit(train), g.BaseJerarquica().fit(train),
            copula, g.ConFiltro(copula, meta),
            tvae, g.ConFiltro(tvae, meta), g.Estratificado(tvae, meta, train),
            ctgan, g.ConFiltro(ctgan, meta), g.Estratificado(ctgan, meta, train)]

    filas = {}
    for gen in gens:
        print(f"\n--- {gen.nombre} ({gen.familia}) ---")
        corridas = []
        for k in range(a.semillas):
            t1 = time.perf_counter()
            df = gen.sample(n, c.SEMILLA + k)
            t_muestra = time.perf_counter() - t1
            if len(df) < n:
                print(f"  AVISO: solo {len(df)} de {n} filas válidas")
            corridas.append(mt.metricas(df, test, train, meta))
            print(f"  semilla {c.SEMILLA + k}: reglas {corridas[-1]['cumple_todas_las_reglas_%']:.1f} %  "
                  f"TSTR-F1 {corridas[-1]['TSTR F1 categoría ↑']:.3f}  muestreo {t_muestra:.2f} s")
        filas[gen.nombre] = pd.DataFrame(corridas)

    media = pd.DataFrame({k: v.mean() for k, v in filas.items()})
    desv = pd.DataFrame({k: v.std(ddof=0) for k, v in filas.items()})
    media.loc["Segundos de entrenamiento"] = pd.Series(
        {k: next((v for b, v in tiempos.items() if k.startswith(b)), 0.0) for k in media.columns})

    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    pd.set_option("display.width", 220)
    print(f"\n=== COMPARACIÓN (n={n} filas, media de {a.semillas} semillas; ↓ menor es mejor, ↑ mayor es mejor) ===")
    print(media.to_string())
    media.to_csv(c.SALIDA / "comparacion_modelos.csv", encoding="utf-8-sig")
    desv.to_csv(c.SALIDA / "comparacion_desviacion.csv", encoding="utf-8-sig")
    try:
        grafico(media, desv, c.SALIDA / "grafico_comparacion.png")
        print("\nGráfico -> salida/grafico_comparacion.png")
    except ImportError:
        print("(matplotlib no instalado: se omite el gráfico)")


if __name__ == "__main__":
    main()

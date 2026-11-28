"""Evalúa el modelo según la sección 3.1.3: reglas, fidelidad, utilidad (TSTR), privacidad
(coincidencias exactas y DCR), variedad, línea base sin IA, prueba funcional y rendimiento.
La comparación con otras familias de modelos generativos está en 04_comparar.py.

  python 03_evaluar.py
"""
import argparse
import json

import numpy as np
import pandas as pd

import comun as c
import metricas as mt


def metricas(nombre, df, real, train, meta) -> dict:
    return {nombre: mt.metricas(df, real, train, meta)}


def graficos(real, sint, base):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib no instalado: se omiten los gráficos; pip install matplotlib)")
        return
    # 1) Curva de pérdidas
    p = c.SALIDA / "curva_perdidas.csv"
    if p.exists():
        L = pd.read_csv(p)
        plt.figure(figsize=(7, 3.5))
        plt.plot(L["Epoch"], L["Generator Loss"], label="Generador")
        plt.plot(L["Epoch"], L["Discriminator Loss"], label="Discriminador")
        plt.xlabel("Época"); plt.ylabel("Pérdida"); plt.title("Curva de entrenamiento de CTGAN"); plt.legend()
        plt.tight_layout(); plt.savefig(c.SALIDA / "grafico_perdidas.png", dpi=150); plt.close()
    # 2) Precio por categoría: real vs CTGAN vs línea base (escala log)
    cats = sorted(real["categoria"].unique())
    fig, ax = plt.subplots(1, len(cats), figsize=(4.2 * len(cats), 3.6), sharey=True)
    for a, k in zip(np.atleast_1d(ax), cats):
        data = [np.log10(d.loc[d.categoria == k, "precio_unitario"]) for d in (real, sint, base)]
        a.boxplot(data, tick_labels=["Real", "CTGAN", "Base"], showfliers=False)
        a.set_title(k, fontsize=10)
    np.atleast_1d(ax)[0].set_ylabel("log10(precio unitario)")
    plt.tight_layout(); plt.savefig(c.SALIDA / "grafico_precio_por_categoria.png", dpi=150); plt.close()
    print("Gráficos guardados en salida/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="Filas a comparar (por defecto, tamaño del conjunto de evaluación)")
    a = ap.parse_args()

    modelo, meta = c.cargar_modelo()
    train = pd.read_csv(c.DATA / "train.csv")
    test = pd.read_csv(c.DATA / "test.csv")
    real = c.de_modelo(c.a_modelo(test))      # conjunto reservado (nunca visto en el entrenamiento)
    ref_train = c.de_modelo(c.a_modelo(train))
    n = a.n or len(real)

    # CTGAN crudo (SIN filtrar): mide qué tan bien aprendió las reglas por sí solo
    modelo.set_random_state(c.SEMILLA)
    sint = c.de_modelo(modelo.sample(n))

    # Línea base sin IA: cada columna al azar por separado
    rng = np.random.default_rng(c.SEMILLA)
    base = pd.DataFrame({col: rng.choice(ref_train[col].to_numpy(), n) for col in c.MODELADAS})

    tabla = {}
    tabla.update(metricas("CTGAN", sint, real, ref_train, meta))
    tabla.update(metricas("Línea base (sin IA)", base, real, ref_train, meta))
    # Referencia: datos reales de entrenamiento vs test = piso de ruido (fidelidad) y techo (TSTR = TRTR)
    tabla.update(metricas("Referencia: train real vs test", ref_train, real, ref_train, meta))
    informe = pd.DataFrame(tabla)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"\n=== EVALUACIÓN (n={n} filas por columna; ↓ = menor es mejor) ===")
    print(informe.to_string())
    informe.to_csv(c.SALIDA / "informe_evaluacion.csv", encoding="utf-8-sig")

    # Prueba funcional: el archivo exportado se re-lee y se valida como lo haría el sistema comercial
    df, info = c.generar_ventas(modelo, meta, 500, semilla=c.SEMILLA)
    ruta = c.SALIDA / "ventas_prueba_500.csv"
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    leido = pd.read_csv(ruta)
    pruebas = {
        "500 filas": len(leido) == 500,
        "columnas exactas": list(leido.columns) == c.COLUMNAS_EXPORT,
        "sin nulos": not leido.isna().any().any(),
        "id_venta únicos": leido["id_venta"].is_unique,
        "subtotal = precio×cantidad×(1−desc)": bool((c.calcular_subtotal(leido) - leido["subtotal"]).abs().max() < 0.005),
        "es_sintetico = sí en todas": bool((leido["es_sintetico"] == "sí").all()),
        "reglas 100 %": bool(c.reglas(leido, meta)["todas"].all()),
    }
    print("\n=== PRUEBA FUNCIONAL (importación simulada) ===")
    for k, v in pruebas.items():
        print(f"  {'OK ' if v else 'FALLA'}  {k}")

    m = json.loads(c.RUTA_META.read_text(encoding="utf-8"))
    print("\n=== RENDIMIENTO ===")
    print(f"  Entrenamiento: {m['segundos_entrenamiento']} s  ({m['epocas']} épocas, {m['filas_train']} filas, {m['dispositivo']})")
    print(f"  Generar 500 ventas válidas: {info['segundos']:.2f} s  (CTGAN ya válido sin filtrar: {info['tasa_validez_cruda']:.1%})")
    graficos(real, sint, base)


if __name__ == "__main__":
    main()

"""Genera ventas sintéticas con el modelo ya entrenado y las exporta a CSV.

  python 02_generar.py --n 500
  python 02_generar.py --n 500 --categoria "Tecnología"
"""
import argparse

import pandas as pd

import comun as c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--categoria", default=None, help="Mobiliario | Suministros de oficina | Tecnología")
    ap.add_argument("--semilla", type=int, default=None, help="Fija la semilla para repetir el mismo archivo")
    ap.add_argument("--salida", default=str(c.SALIDA / "ventas_sinteticas.csv"))
    a = ap.parse_args()

    modelo, meta = c.cargar_modelo()
    df, info = c.generar_ventas(modelo, meta, a.n, a.categoria, a.semilla)
    # utf-8-sig: Excel muestra bien tildes y «sí»
    df.to_csv(a.salida, index=False, encoding="utf-8-sig")

    print(f"{info['entregadas']} ventas en {info['segundos']:.2f} s -> {a.salida}")
    print(f"Válidas directo de CTGAN (antes de filtrar): {info['tasa_validez_cruda']:.1%}")
    print(df.head(8).to_string(index=False))
    print("\nControl de subtotal:", "OK" if (c.calcular_subtotal(df) - df["subtotal"]).abs().max() < 0.005 else "ERROR")


if __name__ == "__main__":
    main()

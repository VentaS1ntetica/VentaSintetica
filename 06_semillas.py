"""Robustez: ¿los resultados dependen de la suerte del entrenamiento?

Entrena CTGAN y TVAE (configuraciones elegidas en 05_ajustar.py) con 3 semillas de
entrenamiento distintas, usando TODO train.csv, y los evalúa en test. Reporta media ± desviación.
La semilla 42 reutiliza los modelos principales ya entrenados (modelos/ctgan_ventas.pt y tvae_ventas.pt).

  python 06_semillas.py                 # ≈35 min en CPU; se puede reanudar
  python 06_semillas.py --resumen

Salidas: salida/semillas_resultados.csv (una fila por modelo y semilla),
         salida/semillas_resumen.csv (media ± desviación), modelos/semillas/*.pt
"""
import argparse
import importlib.util
import json
import time

import numpy as np
import pandas as pd
import torch

import comun as c
import generadores as g
import metricas as mt

DIR = c.MODELOS / "semillas"
DIR.mkdir(exist_ok=True)
RESULTADOS = c.SALIDA / "semillas_resultados.csv"
RESUMEN = c.SALIDA / "semillas_resumen.csv"
SEMILLAS = [42, 43, 44]

# Reutiliza la definición de configuraciones de 05_ajustar.py (no se duplica)
_spec = importlib.util.spec_from_file_location("ajustar", c.RAIZ / "05_ajustar.py")
aj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aj)
MODELOS = {"CTGAN": "CTGAN-D b500 e1000", "TVAE": "TVAE-A b100 e300 (actual)"}

CLAVES = ["cumple_todas_las_reglas_%", "KS precio por categoría ↓", "Error rel. precio mediano/subcat. ↓",
          "TVD marginales (7 col.) ↓", "TVD relaciones entre pares (21) ↓", "TSTR F1 categoría ↑",
          "TSTR R² log(precio) ↑", "DCR ratio (≈1 ideal; ≪1 memoriza)", "Segundos de entrenamiento"]


def obtener_modelo(tipo: str, semilla: int, train_ref: pd.DataFrame):
    """Devuelve (modelo, segundos de entrenamiento). Semilla 42 = modelo principal ya existente."""
    from ctgan import CTGAN, TVAE
    clase = CTGAN if tipo == "CTGAN" else TVAE
    if semilla == 42:
        ruta = c.RUTA_MODELO if tipo == "CTGAN" else g.TVAEGen.RUTA
        meta = c.RUTA_META if tipo == "CTGAN" else g.TVAEGen.RUTA_META
        segundos = json.loads(meta.read_text(encoding="utf-8"))["segundos_entrenamiento"]
    else:
        ruta = DIR / f"{tipo}_s{semilla}.pt"
        segundos = np.nan
        if not ruta.exists():
            torch.manual_seed(semilla)
            np.random.seed(semilla)
            modelo = aj.crear(tipo, aj.CONFIGS[MODELOS[tipo]][1])
            t0 = time.perf_counter()
            modelo.fit(c.a_modelo(train_ref), discrete_columns=c.DISCRETAS)
            segundos = time.perf_counter() - t0
            modelo.save(str(ruta))
    modelo = clase.load(str(ruta))
    modelo.set_device(torch.device("cpu"))
    return modelo, segundos


def resumen():
    r = pd.read_csv(RESULTADOS, encoding="utf-8-sig")
    tabla = {}
    for nombre, grupo in r.groupby("modelo", sort=False):
        num = grupo[[k for k in CLAVES if k in grupo]]
        tabla[nombre] = {k: f"{num[k].mean():.3f} ± {num[k].std(ddof=1):.3f}" for k in num}
        tabla[nombre]["semillas"] = ", ".join(str(s) for s in grupo["semilla_entrenamiento"])
    t = pd.DataFrame(tabla)
    t.to_csv(RESUMEN, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("\n=== ROBUSTEZ: media ± desviación entre semillas de ENTRENAMIENTO (evaluado en test) ===")
    print(t.to_string())

    # ¿La diferencia CTGAN vs TVAE es mayor que la variación entre semillas?
    print("\n=== CTGAN vs TVAE: ¿diferencia real o ruido? (|dif. de medias| > 2 × error estándar) ===")
    a, b = r[r.modelo == "CTGAN"], r[r.modelo == "TVAE"]
    for k in CLAVES[:-1]:
        dif = a[k].mean() - b[k].mean()
        ruido = np.sqrt(a[k].var(ddof=1) / len(a) + b[k].var(ddof=1) / len(b))
        veredicto = "diferencia clara" if abs(dif) > 2 * ruido else "empate (dentro del ruido)"
        print(f"  {k:40s} CTGAN−TVAE = {dif:+.3f}   ruido ≈ {ruido:.3f}   → {veredicto}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resumen", action="store_true")
    a = ap.parse_args()
    if a.resumen:
        resumen()
        return

    train_ref = pd.read_csv(c.DATA / "train.csv")
    meta = c.construir_meta(train_ref)
    train = c.de_modelo(c.a_modelo(train_ref))
    test = c.de_modelo(c.a_modelo(pd.read_csv(c.DATA / "test.csv")))
    hechos = pd.read_csv(RESULTADOS, encoding="utf-8-sig") if RESULTADOS.exists() else pd.DataFrame()

    # Base jerárquica como referencia (no se entrena: solo varía la semilla de muestreo)
    trabajos = [("Base jerárquica", s) for s in SEMILLAS] + [(t, s) for t in MODELOS for s in SEMILLAS]
    base = g.BaseJerarquica().fit(train)
    for nombre, s in trabajos:
        if not hechos.empty and ((hechos.modelo == nombre) & (hechos.semilla_entrenamiento == s)).any():
            continue
        print(f"[{time.strftime('%H:%M')}] {nombre} · semilla {s} ...", flush=True)
        if nombre == "Base jerárquica":
            df, seg = base.sample(len(test), s), 0.0
        else:
            modelo, seg = obtener_modelo(nombre, s, train_ref)
            modelo.set_random_state(c.SEMILLA)          # misma semilla de MUESTREO para todos
            df = c.de_modelo(modelo.sample(len(test)))
        m = mt.metricas(df, test, train, meta)
        m.update({"modelo": nombre, "semilla_entrenamiento": s, "Segundos de entrenamiento": seg})
        hechos = pd.concat([hechos, pd.DataFrame([m])], ignore_index=True)
        hechos.to_csv(RESULTADOS, index=False, encoding="utf-8-sig")
        print(f"  reglas {m['cumple_todas_las_reglas_%']:.1f} % · TVD pares {m['TVD relaciones entre pares (21) ↓']:.3f}"
              f" · TSTR F1 {m['TSTR F1 categoría ↑']:.3f}", flush=True)
    resumen()


if __name__ == "__main__":
    main()

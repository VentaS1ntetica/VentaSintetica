"""Ajuste de hiperparámetros de CTGAN y TVAE con un conjunto de VALIDACIÓN (el test no se toca).

  python 05_ajustar.py                 # entrena todas las configuraciones (≈3-4 h en CPU); se puede reanudar
  python 05_ajustar.py --solo CTGAN-C TVAE-B
  python 05_ajustar.py --resumen       # solo muestra la tabla con lo ya entrenado

Partición: data/train.csv -> 90 % sub-entrenamiento / 10 % validación (estratificado por categoría).
Criterio de elección (fijado ANTES de ver resultados): ranking promedio en 7 métricas de validación.
Salidas: salida/ajuste_resultados.csv, modelos/ajuste/<config>.pt

Después: python 05_ajustar.py --final "<nombre exacto de la config>"
  -> reentrena esa config con TODO train.csv y la deja como modelo principal
     (respalda el anterior en modelos/ctgan_ventas_original.pt).
"""
import argparse
import ctypes
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import comun as c
import metricas as mt

DIR = c.MODELOS / "ajuste"
DIR.mkdir(exist_ok=True)
RESULTADOS = c.SALIDA / "ajuste_resultados.csv"

CONFIGS = {
    # nombre: (modelo, parámetros que cambian respecto de la base)
    "CTGAN-A b100 e300 (original)": ("CTGAN", dict(batch_size=100, epochs=300)),
    "CTGAN-B b100 e1000":           ("CTGAN", dict(batch_size=100, epochs=1000)),
    "CTGAN-C b500 e300":            ("CTGAN", dict(batch_size=500, epochs=300)),
    "CTGAN-D b500 e1000":           ("CTGAN", dict(batch_size=500, epochs=1000)),
    "CTGAN-E b500 e1000 disc2":     ("CTGAN", dict(batch_size=500, epochs=1000, discriminator_steps=2)),
    "CTGAN-F b500 e1000 red512":    ("CTGAN", dict(batch_size=500, epochs=1000,
                                                   generator_dim=(512, 512), discriminator_dim=(512, 512))),
    "TVAE-A b100 e300 (actual)":    ("TVAE", dict(batch_size=100, epochs=300)),
    "TVAE-B b500 e300":             ("TVAE", dict(batch_size=500, epochs=300)),
    "TVAE-C b500 e1000":            ("TVAE", dict(batch_size=500, epochs=1000)),
}

# Métricas del criterio de elección: (columna, ¿mayor es mejor?)
CRITERIO = [
    ("cumple_todas_las_reglas_%", True),
    ("Respeto a la condición_% ↑", True),
    ("TVD relaciones entre pares (21) ↓", False),
    ("KS precio por categoría ↓", False),
    ("Error rel. precio mediano/subcat. ↓", False),
    ("TSTR F1 categoría ↑", True),
    ("TSTR R² log(precio) ↑", True),
]
RANKING = "RANKING PROMEDIO (menor = mejor)"


def ram_pico_mb() -> float:
    """Pico de memoria del proceso en MB (solo Windows; -1 en otros sistemas)."""
    if sys.platform != "win32":
        return -1.0
    import ctypes.wintypes as w

    class PMC(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                    ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = w.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(PMC), w.DWORD]
    p = PMC()
    p.cb = ctypes.sizeof(p)
    ok = k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.PeakWorkingSetSize / 2**20 if ok else -1.0


def particion():
    train = pd.read_csv(c.DATA / "train.csv")
    sub, val = train_test_split(train, test_size=0.1, random_state=c.SEMILLA, stratify=train["categoria"])
    return sub, val


def crear(tipo: str, params: dict, verbose: bool = False):
    from ctgan import CTGAN, TVAE
    if tipo == "CTGAN":
        base = dict(embedding_dim=128, generator_dim=(256, 256), discriminator_dim=(256, 256), pac=10,
                    generator_lr=2e-4, discriminator_lr=2e-4, generator_decay=1e-6, discriminator_decay=1e-6,
                    discriminator_steps=1, log_frequency=True)
        base.update(params)
        return CTGAN(**base, enable_gpu=False, verbose=verbose)
    base = dict(embedding_dim=128, compress_dims=(128, 128), decompress_dims=(128, 128))
    base.update(params)
    return TVAE(**base, enable_gpu=False, verbose=verbose)


def respeto_condicion(modelo, subcategorias, semilla) -> float:
    """% de filas que salen de la subcategoría pedida (promedio entre subcategorías). Solo CTGAN."""
    vals = []
    for i, s in enumerate(subcategorias):
        modelo.set_random_state(semilla + i)
        df = modelo.sample(200, "subcategoria", s)
        vals.append((df["subcategoria"] == s).mean())
    return 100 * float(np.mean(vals))


def evaluar(modelo, tipo, sub_neg, val_neg, meta, semillas=(42, 43), n=2000) -> dict:
    corridas = []
    for s in semillas:
        modelo.set_random_state(s)
        corridas.append(mt.metricas(c.de_modelo(modelo.sample(n)), val_neg, sub_neg, meta))
    m = pd.DataFrame(corridas).mean().to_dict()
    m["Respeto a la condición_% ↑"] = (respeto_condicion(modelo, sorted(sub_neg["subcategoria"].unique()), 42)
                                      if tipo == "CTGAN" else np.nan)
    return m


def resumen():
    if not RESULTADOS.exists():
        print("Aún no hay resultados.")
        return None
    r = pd.read_csv(RESULTADOS, index_col=0, encoding="utf-8-sig")
    rangos = []
    for col, mayor in CRITERIO:
        if col not in r:
            continue
        rk = f"rank {col}"
        for tipo in ("CTGAN", "TVAE"):         # se compara cada config solo con las de su mismo modelo
            idx = r.index.str.startswith(tipo)
            if r.loc[idx, col].notna().any():
                r.loc[idx, rk] = r.loc[idx, col].rank(ascending=not mayor)
        rangos.append(rk)
    r[RANKING] = r[[x for x in rangos if x in r]].mean(axis=1)
    cols = [k for k, _ in CRITERIO] + ["Segundos de entrenamiento", "RAM pico (MB)", RANKING]
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    pd.set_option("display.width", 250)
    print("\n=== AJUSTE EN VALIDACIÓN (el ranking compara configs del MISMO modelo) ===")
    print(r[[x for x in cols if x in r]].T.to_string())
    for tipo in ("CTGAN", "TVAE"):
        sub = r[r.index.str.startswith(tipo)]
        if len(sub):
            print(f"\nMejor {tipo}: {sub[RANKING].idxmin()}")
    return r


def final(nombre: str):
    """Reentrena la config elegida con TODO train.csv y la deja como modelo principal."""
    tipo, params = CONFIGS[nombre]
    train = pd.read_csv(c.DATA / "train.csv")
    torch.manual_seed(c.SEMILLA)
    np.random.seed(c.SEMILLA)
    modelo = crear(tipo, params, verbose=True)
    t0 = time.perf_counter()
    modelo.fit(c.a_modelo(train), discrete_columns=c.DISCRETAS)
    seg = time.perf_counter() - t0
    if tipo == "CTGAN":
        if c.RUTA_MODELO.exists() and not (c.MODELOS / "ctgan_ventas_original.pt").exists():
            shutil.copy(c.RUTA_MODELO, c.MODELOS / "ctgan_ventas_original.pt")
            shutil.copy(c.RUTA_META, c.MODELOS / "metadatos_original.json")
        modelo.save(str(c.RUTA_MODELO))
        modelo.loss_values.to_csv(c.SALIDA / "curva_perdidas.csv", index=False)
        meta = c.construir_meta(train)
        meta.update({"config": nombre, "epocas": params["epochs"], "batch": params["batch_size"],
                     "filas_train": len(train), "segundos_entrenamiento": round(seg, 1),
                     "dispositivo": "cpu", "torch": torch.__version__})
        c.RUTA_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Modelo principal actualizado: {c.RUTA_MODELO} ({seg/60:.1f} min)")
    else:
        modelo.save(str(c.MODELOS / "tvae_ventas.pt"))
        (c.MODELOS / "tvae_metadatos.json").write_text(json.dumps(
            {"config": nombre, "epocas": params["epochs"], "batch": params["batch_size"],
             "segundos_entrenamiento": round(seg, 1)}), encoding="utf-8")
        print(f"TVAE actualizado ({seg/60:.1f} min)")
    print("Ahora ejecuta: python 03_evaluar.py  y  python 04_comparar.py  (evaluación final en test)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", nargs="*", help="Prefijos de configs, ej. CTGAN-C TVAE-B")
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--final", help="Nombre exacto de la config a reentrenar con todo train.csv")
    a = ap.parse_args()
    if a.resumen:
        resumen()
        return
    if a.final:
        final(a.final)
        return

    sub, val = particion()
    sub_neg, val_neg = c.de_modelo(c.a_modelo(sub)), c.de_modelo(c.a_modelo(val))
    meta = c.construir_meta(sub)
    print(f"Sub-entrenamiento: {len(sub)} filas · Validación: {len(val)} filas · hilos CPU: {torch.get_num_threads()}")

    hechos = pd.read_csv(RESULTADOS, index_col=0, encoding="utf-8-sig") if RESULTADOS.exists() else pd.DataFrame()
    pendientes = [k for k in CONFIGS if k not in hechos.index]
    if a.solo:
        pendientes = [k for k in pendientes if any(k.startswith(p) for p in a.solo)]
    print(f"Pendientes ({len(pendientes)}): " + ", ".join(pendientes), flush=True)

    for nombre in pendientes:
        tipo, params = CONFIGS[nombre]
        print(f"\n[{time.strftime('%H:%M')}] Entrenando {nombre} ...", flush=True)
        torch.manual_seed(c.SEMILLA)
        np.random.seed(c.SEMILLA)
        modelo = crear(tipo, params)
        t0 = time.perf_counter()
        modelo.fit(c.a_modelo(sub), discrete_columns=c.DISCRETAS)
        seg = time.perf_counter() - t0
        modelo.save(str(DIR / f"{nombre.split()[0]}.pt"))
        m = evaluar(modelo, tipo, sub_neg, val_neg, meta)
        m["Segundos de entrenamiento"] = round(seg, 1)
        m["RAM pico (MB)"] = round(ram_pico_mb())
        fila = pd.DataFrame([m], index=[nombre])
        hechos = fila if hechos.empty else pd.concat([hechos.drop(index=nombre, errors="ignore"), fila])
        hechos.to_csv(RESULTADOS, encoding="utf-8-sig")       # guarda tras CADA config (reanudable)
        cond = m["Respeto a la condición_% ↑"]
        print(f"  listo en {seg/60:.1f} min · reglas {m['cumple_todas_las_reglas_%']:.1f} % · "
              f"respeto condición {'—' if np.isnan(cond) else f'{cond:.1f} %'} · TVD pares "
              f"{m['TVD relaciones entre pares (21) ↓']:.3f} · RAM pico {m['RAM pico (MB)']:.0f} MB", flush=True)

    resumen()


if __name__ == "__main__":
    main()

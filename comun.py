"""Funciones compartidas por todos los scripts: esquema de datos, transformación
hacia/desde el modelo, reglas de negocio y generación de ventas sintéticas."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# En Windows, si la salida se redirige a un archivo, Python usa cp1252 y falla con "↓", "≈", etc.
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

RAIZ = Path(__file__).resolve().parent
DATA, MODELOS, SALIDA = RAIZ / "data", RAIZ / "modelos", RAIZ / "salida"
for _d in (DATA, MODELOS, SALIDA):
    _d.mkdir(exist_ok=True)

RUTA_MODELO = MODELOS / "ctgan_ventas.pt"
RUTA_META = MODELOS / "metadatos.json"

SEMILLA = 42
ANIO_EXPORT = 2026  # año que se asigna a las fechas al exportar

# Columnas que ve el modelo. Todo lo discreto va como texto (one-hot en CTGAN),
# así cantidad y descuento solo pueden tomar valores que existen en el historial.
DISCRETAS = ["mes", "categoria", "subcategoria", "cantidad", "descuento",
             "modalidad_envio", "segmento"]
CONTINUAS = ["precio_log"]          # log1p(precio_unitario): estabiliza el rango de precios
MODELADAS = ["mes", "categoria", "subcategoria", "precio_unitario", "cantidad",
             "descuento", "modalidad_envio", "segmento"]

COLUMNAS_REFERENCIA = ["id_venta", "fecha", "categoria", "subcategoria", "precio_unitario",
                       "cantidad", "descuento", "modalidad_envio", "segmento", "subtotal"]
COLUMNAS_EXPORT = COLUMNAS_REFERENCIA + ["es_sintetico"]


# ----------------------------------------------------------------------------
# Transformaciones tabla de ventas  <->  tabla del modelo
# ----------------------------------------------------------------------------
def a_modelo(df: pd.DataFrame) -> pd.DataFrame:
    """Tabla de referencia -> tabla de entrenamiento de CTGAN."""
    m = pd.DataFrame()
    m["mes"] = pd.to_datetime(df["fecha"]).dt.month.astype(int).astype(str).to_numpy()
    m["categoria"] = df["categoria"].astype(str).to_numpy()
    m["subcategoria"] = df["subcategoria"].astype(str).to_numpy()
    m["cantidad"] = df["cantidad"].astype(int).astype(str).to_numpy()
    m["descuento"] = df["descuento"].astype(float).map(lambda x: f"{x:.2f}").to_numpy()
    m["modalidad_envio"] = df["modalidad_envio"].astype(str).to_numpy()
    m["segmento"] = df["segmento"].astype(str).to_numpy()
    m["precio_log"] = np.log1p(df["precio_unitario"].astype(float).to_numpy())
    return m[DISCRETAS + CONTINUAS]


def de_modelo(m: pd.DataFrame) -> pd.DataFrame:
    """Salida cruda de CTGAN -> columnas de negocio (sin ID, fecha ni subtotal)."""
    d = pd.DataFrame()
    d["mes"] = m["mes"].astype(int).to_numpy()
    d["categoria"] = m["categoria"].astype(str).to_numpy()
    d["subcategoria"] = m["subcategoria"].astype(str).to_numpy()
    d["precio_unitario"] = np.round(np.expm1(m["precio_log"].astype(float).to_numpy()), 2)
    d["cantidad"] = m["cantidad"].astype(int).to_numpy()
    d["descuento"] = m["descuento"].astype(float).to_numpy()
    d["modalidad_envio"] = m["modalidad_envio"].astype(str).to_numpy()
    d["segmento"] = m["segmento"].astype(str).to_numpy()
    return d[MODELADAS]


# ----------------------------------------------------------------------------
# Reglas de negocio (sección 3.1.3 de la propuesta)
# ----------------------------------------------------------------------------
def construir_meta(train: pd.DataFrame) -> dict:
    """Rangos y catálogos que salen SOLO del conjunto de entrenamiento."""
    return {
        "categorias": sorted(train["categoria"].unique().tolist()),
        "cat_sub": {k: sorted(g["subcategoria"].unique().tolist())
                    for k, g in train.groupby("categoria")},
        "rango_precio": {k: [float(g["precio_unitario"].min()), float(g["precio_unitario"].max())]
                         for k, g in train.groupby("categoria")},
        "descuento_max": float(train["descuento"].max()),
    }


def reglas(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Devuelve una tabla booleana: una columna por regla y 'todas' al final."""
    lo = df["categoria"].map(lambda c: meta["rango_precio"].get(c, [np.nan, np.nan])[0])
    hi = df["categoria"].map(lambda c: meta["rango_precio"].get(c, [np.nan, np.nan])[1])
    pares = {(c, s) for c, subs in meta["cat_sub"].items() for s in subs}
    r = pd.DataFrame(index=df.index)
    r["precio_en_rango"] = (df["precio_unitario"] > 0) & (df["precio_unitario"] >= lo) & (df["precio_unitario"] <= hi)
    r["cantidad_valida"] = (df["cantidad"] >= 1) & (df["cantidad"] == df["cantidad"].round())
    r["descuento_en_rango"] = (df["descuento"] >= 0) & (df["descuento"] <= meta["descuento_max"])
    r["categoria_subcat_coherente"] = [(c, s) in pares for c, s in zip(df["categoria"], df["subcategoria"])]
    r["todas"] = r.all(axis=1)
    return r


def calcular_subtotal(df: pd.DataFrame) -> pd.Series:
    return (df["precio_unitario"] * df["cantidad"] * (1 - df["descuento"])).round(2)


# ----------------------------------------------------------------------------
# Generación + exportación
# ----------------------------------------------------------------------------
def cargar_modelo():
    import torch
    from ctgan import CTGAN
    if not RUTA_MODELO.exists():
        raise FileNotFoundError("No existe el modelo. Ejecuta primero: python 01_entrenar.py")
    meta = json.loads(RUTA_META.read_text(encoding="utf-8"))
    modelo = CTGAN.load(str(RUTA_MODELO))
    modelo.set_device(torch.device("cpu"))
    return modelo, meta


def cargar_tvae():
    """Carga TVAE (entrenado por 04_comparar.py) con los mismos metadatos de reglas."""
    import torch
    from ctgan import TVAE
    ruta = MODELOS / "tvae_ventas.pt"
    if not ruta.exists():
        raise FileNotFoundError("No existe TVAE. Ejecuta primero: python 04_comparar.py")
    modelo = TVAE.load(str(ruta))
    modelo.set_device(torch.device("cpu"))
    return modelo


def exportar(df: pd.DataFrame, semilla: int = SEMILLA, anio: int = ANIO_EXPORT) -> pd.DataFrame:
    """Agrega lo que NO aprende el modelo: id, día, subtotal y marca de sintético."""
    rng = np.random.default_rng(semilla)
    out = df.reset_index(drop=True).copy()
    base = pd.DataFrame({"year": anio, "month": out["mes"], "day": 1})
    dias = pd.to_datetime(base).dt.days_in_month.to_numpy()
    dia = (rng.random(len(out)) * dias).astype(int) + 1
    out["fecha"] = pd.to_datetime(pd.DataFrame({"year": anio, "month": out["mes"], "day": dia})).dt.strftime("%Y-%m-%d")
    out["id_venta"] = [f"V-{i:05d}" for i in range(1, len(out) + 1)]
    out["subtotal"] = calcular_subtotal(out)
    out["es_sintetico"] = "sí"
    return out[COLUMNAS_EXPORT]


def generar_ventas(modelo, meta: dict, n: int, categoria: str | None = None,
                   semilla: int | None = SEMILLA, max_rondas: int = 30):
    """Genera n ventas que cumplen TODAS las reglas (muestreo con rechazo).

    Devuelve (tabla lista para exportar, info). info['tasa_validez_cruda'] es el
    porcentaje de filas que CTGAN produjo ya válidas, antes de filtrar.
    """
    if categoria is not None and categoria not in meta["categorias"]:
        raise ValueError(f"Categoría '{categoria}' no existe. Opciones: {meta['categorias']}")
    if semilla is not None:
        modelo.set_random_state(semilla)

    t0 = time.perf_counter()
    buenas, total, validas, rondas = [], 0, 0, 0
    while validas < n and rondas < max_rondas:
        rondas += 1
        tasa = validas / total if total else 0.5   # rendimiento observado -> pide lo justo
        pedir = int(min(20000, (n - validas) / max(tasa, 0.02) * 1.2)) + 50
        # Solo CTGAN acepta condición; TVAE genera sin ella y el filtro de abajo deja la categoría
        condicionable = categoria and type(modelo).__name__ == "CTGAN"
        crudo = modelo.sample(pedir, "categoria", categoria) if condicionable else modelo.sample(pedir)
        df = de_modelo(crudo)
        ok = reglas(df, meta)["todas"].to_numpy()
        if categoria:  # CTGAN solo AUMENTA la probabilidad de la categoría: se filtra
            ok = ok & (df["categoria"].to_numpy() == categoria)
        total += len(df)
        validas += int(ok.sum())
        buenas.append(df[ok])
    final = pd.concat(buenas, ignore_index=True).head(n)
    info = {
        "pedidas": n, "entregadas": len(final), "rondas": rondas,
        "generadas_crudas": total, "validas_crudas": validas,
        "tasa_validez_cruda": validas / total if total else 0.0,
        "segundos": time.perf_counter() - t0,
    }
    return exportar(final, semilla=semilla if semilla is not None else SEMILLA), info

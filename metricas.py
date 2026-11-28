"""Métricas de evaluación compartidas por 03_evaluar.py y 04_comparar.py.

Tres ejes de calidad de los datos sintéticos:
  1. Fidelidad  : ¿se parecen las distribuciones a las reales? (reglas, KS, TVD)
  2. Utilidad   : ¿sirven para entrenar un modelo que funcione con datos reales? (TSTR)
  3. Privacidad : ¿copian filas del entrenamiento? (coincidencias exactas, DCR)

Todas las comparaciones se hacen contra el conjunto de EVALUACIÓN (test), que
ningún generador vio al entrenar.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score
from sklearn.neighbors import NearestNeighbors

import comun as c

DISC_NEGOCIO = ["mes", "categoria", "subcategoria", "cantidad", "descuento", "modalidad_envio", "segmento"]


# ----------------------------------------------------------------------------
# 1. Fidelidad
# ----------------------------------------------------------------------------
def tvd(a: pd.Series, b: pd.Series) -> float:
    """Distancia de variación total entre dos distribuciones discretas (0 = iguales, 1 = disjuntas)."""
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    return float(0.5 * np.abs(pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).sum())


def tvd_pares(real: pd.DataFrame, sint: pd.DataFrame) -> float:
    """TVD promedio de las 21 distribuciones conjuntas de pares de columnas discretas."""
    vals = []
    for x, y in itertools.combinations(DISC_NEGOCIO, 2):
        vals.append(tvd(real[x].astype(str) + "|" + real[y].astype(str),
                        sint[x].astype(str) + "|" + sint[y].astype(str)))
    return float(np.mean(vals))


def ks_por_categoria(real, sint) -> float:
    vals = [ks_2samp(real.loc[real.categoria == k, "precio_unitario"],
                     sint.loc[sint.categoria == k, "precio_unitario"]).statistic
            for k in real["categoria"].unique() if (sint.categoria == k).sum() > 1]
    return float(np.mean(vals)) if vals else 1.0


def error_precio_medio(real, sint) -> float:
    """Métrica original de la propuesta: error relativo del precio MEDIO por categoría."""
    mr, ms = real.groupby("categoria")["precio_unitario"].mean(), sint.groupby("categoria")["precio_unitario"].mean()
    return float(((ms.reindex(mr.index) - mr).abs() / mr).fillna(1.0).mean())


def error_precio_mediano_subcat(real, sint) -> float:
    """Error relativo del precio MEDIANO por subcategoría: más robusto a precios extremos y más fino."""
    mr = real.groupby("subcategoria")["precio_unitario"].median()
    ms = sint.groupby("subcategoria")["precio_unitario"].median().reindex(mr.index)
    return float(((ms - mr).abs() / mr).fillna(1.0).mean())


# ----------------------------------------------------------------------------
# 3. Privacidad
# ----------------------------------------------------------------------------
def centavos(df):
    out = df[c.MODELADAS].copy()
    out["precio_unitario"] = (out["precio_unitario"] * 100).round().astype(int)
    return out


def coincidencias(sint, train) -> float:
    fusion = centavos(sint).merge(centavos(train).drop_duplicates(), how="left", indicator=True)
    return float((fusion["_merge"] == "both").mean())


def filas_unicas(df) -> float:
    return 1 - float(centavos(df).duplicated().mean())


def _codificar(df: pd.DataFrame, columnas, escala: float) -> np.ndarray:
    """One-hot de lo discreto + log(precio) estandarizado. Cada columna distinta suma 1 a la distancia²."""
    oh = pd.get_dummies(df[DISC_NEGOCIO].astype(str)).reindex(columns=columnas, fill_value=0)
    precio = np.log1p(df["precio_unitario"].to_numpy(float)) / escala
    return np.column_stack([oh.to_numpy(float) / np.sqrt(2), precio])


def dcr(sint: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Distance to Closest Record.

    Para cada fila sintética se busca la fila de entrenamiento más parecida, y se
    compara con lo mismo medido para el conjunto de evaluación (filas reales que
    el modelo nunca vio). Si las sintéticas están MÁS cerca del entrenamiento que
    filas reales nuevas, el modelo está memorizando.
    """
    columnas = pd.get_dummies(train[DISC_NEGOCIO].astype(str)).columns
    escala = float(np.log1p(train["precio_unitario"]).std())
    nn = NearestNeighbors(n_neighbors=1).fit(_codificar(train, columnas, escala))
    d_sint = nn.kneighbors(_codificar(sint, columnas, escala))[0][:, 0]
    d_test = nn.kneighbors(_codificar(test, columnas, escala))[0][:, 0]
    umbral = np.quantile(d_test, 0.05)
    return {
        # ≈1 ideal; ≪1 = memoriza. max(...) evita 0/0 si el test tuviera filas idénticas al train
        "dcr_ratio": float(np.median(d_sint) / max(np.median(d_test), 1e-9)),
        "demasiado_cerca_%": 100 * float((d_sint < umbral).mean()),   # ≈5 % ideal
    }


# ----------------------------------------------------------------------------
# 2. Utilidad: TSTR (Train on Synthetic, Test on Real)
# ----------------------------------------------------------------------------
def _X(df, cat_cols, num_cols, columnas=None):
    X = pd.get_dummies(df[cat_cols].astype(str))
    for col in num_cols:
        X[col] = df[col].to_numpy(float)
    return X if columnas is None else X.reindex(columns=columnas, fill_value=0)


def tstr(entreno: pd.DataFrame, test: pd.DataFrame, semilla: int = c.SEMILLA) -> dict:
    """Entrena dos modelos con `entreno` (sintético) y los evalúa con datos REALES.

    - Clasificación: predecir la categoría a partir de precio, cantidad, descuento,
      mes, envío y segmento (sin subcategoría, que la delata). Métrica: F1 macro.
    - Regresión: predecir log(precio) a partir de todo lo demás. Métrica: R².
    """
    out = {}
    cat, num = ["mes", "modalidad_envio", "segmento"], ["cantidad", "descuento", "precio_unitario"]
    if entreno["categoria"].nunique() > 1:
        Xtr = _X(entreno, cat, num)
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=semilla)
        clf.fit(Xtr, entreno["categoria"])
        pred = clf.predict(_X(test, cat, num, Xtr.columns))
        out["f1"] = float(f1_score(test["categoria"], pred, average="macro"))
    else:
        out["f1"] = 0.0

    cat, num = ["mes", "categoria", "subcategoria", "modalidad_envio", "segmento"], ["cantidad", "descuento"]
    Xtr = _X(entreno, cat, num)
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=semilla)
    reg.fit(Xtr, np.log1p(entreno["precio_unitario"]))
    pred = reg.predict(_X(test, cat, num, Xtr.columns))
    out["r2"] = float(r2_score(np.log1p(test["precio_unitario"]), pred))
    return out


# ----------------------------------------------------------------------------
# Tabla completa
# ----------------------------------------------------------------------------
def metricas(df: pd.DataFrame, real: pd.DataFrame, train: pd.DataFrame, meta: dict) -> dict:
    """`df` = datos a evaluar, `real` = test, `train` = entrenamiento (todos en formato de negocio)."""
    r = c.reglas(df, meta)
    m = {"cumple_todas_las_reglas_%": 100 * r["todas"].mean()}
    for col in r.columns[:-1]:
        m[f"  {col}_%"] = 100 * r[col].mean()
    t = tstr(df, real)
    d = dcr(df, train, real)
    m.update({
        # Fidelidad
        "KS precio (global) ↓": ks_2samp(real["precio_unitario"], df["precio_unitario"]).statistic,
        "KS precio por categoría ↓": ks_por_categoria(real, df),
        "Error rel. precio medio/categoría ↓": error_precio_medio(real, df),
        "Error rel. precio mediano/subcat. ↓": error_precio_mediano_subcat(real, df),
        "TVD marginales (7 col.) ↓": float(np.mean([tvd(real[x], df[x]) for x in DISC_NEGOCIO])),
        "TVD relaciones entre pares (21) ↓": tvd_pares(real, df),
        # Utilidad
        "TSTR F1 categoría ↑": t["f1"],
        "TSTR R² log(precio) ↑": t["r2"],
        # Privacidad y variedad
        "Coincidencias exactas con train_% ↓": 100 * coincidencias(df, train),
        "DCR ratio (≈1 ideal; ≪1 memoriza)": d["dcr_ratio"],
        "Demasiado cerca del train_% (≈5 ideal)": d["demasiado_cerca_%"],
        "Filas únicas_%": 100 * filas_unicas(df),
        "Subcategorías cubiertas": df["subcategoria"].nunique(),
    })
    return m

"""Métricas de texto (BLEU, ROUGE) y métricas propias del rubro para las ventas sintéticas.

Idea: cada venta se escribe como una "frase" con un orden fijo de campos,
por ejemplo

    categoria=Tecnología subcategoria=Teléfonos precio=p7 descuento=0.20
    cantidad=2 segmento=Consumidor modalidad_envio=Estándar mes=3

y se comparan las frases sintéticas con las frases reales del conjunto de
evaluación con las mismas métricas que se usan para texto generado:

  BLEU-n   (precisión) ¿qué parte de los n-gramas sintéticos existe en ventas reales?
           Un n-grama son n campos seguidos: "subcategoria=Teléfonos precio=p7" es un
           bigrama que dice "un teléfono de ese rango de precio". Si no aparece en
           ninguna venta real, el modelo lo inventó.
  ROUGE-n  (cobertura) ¿qué parte de los n-gramas reales, con su frecuencia,
           reproduce el sintético? Penaliza al generador que solo copia lo común.
  ROUGE-L  para cada venta sintética, la venta real más parecida (subsecuencia común
           más larga). Como los campos van siempre en el mismo orden, equivale a la
           fracción de campos que coinciden con la venta real más cercana. 1,0 = copia
           exacta: alto es realista, pero 1,0 en todas las filas sería memorizar.
  Distinct-4  fracción de 4-gramas distintos: diversidad (bajo = colapso de modos).

El precio es continuo, así que se discretiza en deciles calculados SOLO con el
entrenamiento (p0 … p9).

Métrica del rubro (análoga al "clinical term recall" en medicina o al
"technical wording recall" en detección de engaños): en ventas, los "términos
técnicos" son las combinaciones que un analista reconoce como válidas del
negocio: el catálogo (categoría·subcategoría), el rango de precio de cada
subcategoría, la política de descuento, la logística y la estacionalidad.

  recall de términos  ¿qué fracción de los términos que aparecen en las ventas
                      reales también aparece en el sintético?
  términos inventados ¿qué porcentaje de las filas sintéticas usa un término que
                      NUNCA aparece en el entrenamiento? (la "alucinación" del generador)
"""
from collections import Counter

import numpy as np
import pandas as pd

ORDEN = ["categoria", "subcategoria", "precio", "descuento", "cantidad", "segmento", "modalidad_envio", "mes"]

# Términos del rubro: nombre -> campos que lo forman
TERMINOS = {
    "catálogo (categoría·subcategoría)": ["categoria", "subcategoria"],
    "precio de cada subcategoría": ["subcategoria", "precio"],
    "descuento por subcategoría": ["subcategoria", "descuento"],
    "logística (envío·segmento)": ["modalidad_envio", "segmento"],
    "estacionalidad (subcategoría·mes)": ["subcategoria", "mes"],
}


# ----------------------------------------------------------------------------
# Ventas -> frases
# ----------------------------------------------------------------------------
def cortes_precio(train: pd.DataFrame, k: int = 10) -> np.ndarray:
    """Bordes interiores de los k cuantiles del precio en el ENTRENAMIENTO."""
    return np.unique(np.quantile(train["precio_unitario"].to_numpy(float), np.linspace(0, 1, k + 1)[1:-1]))


def tokens(df: pd.DataFrame, cortes: np.ndarray) -> np.ndarray:
    """Matriz (filas × 8) de tokens 'campo=valor' en el orden fijo ORDEN."""
    d = {
        "categoria": df["categoria"].astype(str).to_numpy(),
        "subcategoria": df["subcategoria"].astype(str).to_numpy(),
        "precio": np.char.add("p", np.searchsorted(cortes, df["precio_unitario"].to_numpy(float),
                                                    side="right").astype(str)),
        "descuento": np.array([f"{x:.2f}" for x in df["descuento"].astype(float)]),
        "cantidad": df["cantidad"].astype(int).astype(str).to_numpy(),
        "segmento": df["segmento"].astype(str).to_numpy(),
        "modalidad_envio": df["modalidad_envio"].astype(str).to_numpy(),
        "mes": df["mes"].astype(int).astype(str).to_numpy(),
    }
    return np.array([[f"{col}={v}" for v in d[col]] for col in ORDEN], dtype=object).T


def frases(df: pd.DataFrame, cortes: np.ndarray) -> list[str]:
    return [" ".join(fila) for fila in tokens(df, cortes)]


def _ngramas(tok: np.ndarray, n: int) -> list[tuple]:
    """Todos los n-gramas de todas las filas (cada fila tiene 8 - n + 1)."""
    return [tuple(fila[i:i + n]) for fila in tok for i in range(tok.shape[1] - n + 1)]


# ----------------------------------------------------------------------------
# BLEU, ROUGE y diversidad
# ----------------------------------------------------------------------------
def bleu(sint: np.ndarray, real: np.ndarray, n_max: int = 4) -> dict:
    """BLEU con todo el corpus real como referencia (como en Texygen para GANs de texto).

    Cada campo lleva su nombre, así que un n-grama aparece a lo sumo una vez por fila y
    el recorte de BLEU no cambia nada. Todas las frases miden 8 tokens: la penalización
    por brevedad vale 1. BLEU-n = media geométrica de las precisiones p1 … pn.
    """
    p = []
    for n in range(1, n_max + 1):
        ref = set(_ngramas(real, n))
        gen = _ngramas(sint, n)
        p.append(sum(g in ref for g in gen) / len(gen))
    out = {f"p{n}": p[n - 1] for n in range(1, n_max + 1)}
    for n in (2, 4):
        out[f"BLEU-{n}"] = float(np.exp(np.mean(np.log(np.maximum(p[:n], 1e-12)))))
    return out


def rouge_n(sint: np.ndarray, real: np.ndarray, n: int) -> float:
    """ROUGE-n recall de corpus: n-gramas reales (con su frecuencia) que el sintético reproduce.
    Los conteos sintéticos se escalan al tamaño del corpus real para comparar frecuencias."""
    cr, cs = Counter(_ngramas(real, n)), Counter(_ngramas(sint, n))
    escala = sum(cr.values()) / max(sum(cs.values()), 1)
    return float(sum(min(v, cs.get(k, 0) * escala) for k, v in cr.items()) / sum(cr.values()))


def rouge_l(sint: np.ndarray, real: np.ndarray, bloque: int = 256) -> float:
    """ROUGE-L medio contra la venta real más parecida.

    Con campos en orden fijo y tokens que llevan el nombre del campo, la subsecuencia
    común más larga entre dos frases es exactamente el número de posiciones iguales,
    así que se calcula de forma vectorizada."""
    vocab = {t: i for i, t in enumerate(sorted(set(sint.ravel()) | set(real.ravel())))}
    s = np.vectorize(vocab.get, otypes=[np.int32])(sint)
    r = np.vectorize(vocab.get, otypes=[np.int32])(real)
    mejores = []
    for i in range(0, len(s), bloque):
        iguales = (s[i:i + bloque, None, :] == r[None, :, :]).sum(axis=2)
        mejores.append(iguales.max(axis=1))
    return float(np.concatenate(mejores).mean() / s.shape[1])


def distinct_n(sint: np.ndarray, n: int = 4) -> float:
    gen = _ngramas(sint, n)
    return len(set(gen)) / len(gen)


# ----------------------------------------------------------------------------
# Métrica del rubro: recall de términos del negocio
# ----------------------------------------------------------------------------
def _terminos(tok: np.ndarray, campos: list[str]) -> list[tuple]:
    idx = [ORDEN.index(cpo) for cpo in campos]
    return [tuple(fila[idx]) for fila in tok]


def terminos_rubro(sint: np.ndarray, real: np.ndarray, train: np.ndarray) -> dict:
    """Por familia de términos: recall contra el test y % de filas sintéticas con términos inventados."""
    recall, inventados = {}, {}
    for nombre, campos in TERMINOS.items():
        t_real, t_train = set(_terminos(real, campos)), set(_terminos(train, campos))
        t_sint = _terminos(sint, campos)
        recall[nombre] = len(t_real & set(t_sint)) / len(t_real)
        inventados[nombre] = 100 * float(np.mean([t not in t_train for t in t_sint]))
    return {"recall": recall, "inventados_%": inventados,
            "recall_media": float(np.mean(list(recall.values()))),
            "inventados_media_%": float(np.mean(list(inventados.values())))}


# ----------------------------------------------------------------------------
# Tabla completa
# ----------------------------------------------------------------------------
def metricas_texto(df: pd.DataFrame, real: pd.DataFrame, train: pd.DataFrame) -> dict:
    """`df` = datos a evaluar, `real` = test, `train` = entrenamiento (formato de negocio)."""
    cortes = cortes_precio(train)
    s, r, t = tokens(df, cortes), tokens(real, cortes), tokens(train, cortes)
    b = bleu(s, r)
    rub = terminos_rubro(s, r, t)
    out = {
        "BLEU-2 ↑": b["BLEU-2"],
        "BLEU-4 ↑": b["BLEU-4"],
        "ROUGE-1 ↑": rouge_n(s, r, 1),
        "ROUGE-2 ↑": rouge_n(s, r, 2),
        "ROUGE-L ↑ (1 = copia)": rouge_l(s, r),
        "Distinct-4 (≈ real ideal)": distinct_n(s, 4),
        "Recall términos del rubro ↑": rub["recall_media"],
        "Términos inventados_% ↓": rub["inventados_media_%"],
    }
    for nombre in TERMINOS:
        out[f"  recall {nombre}"] = rub["recall"][nombre]
    for nombre in TERMINOS:
        out[f"  inventados {nombre}_%"] = rub["inventados_%"][nombre]
    return out

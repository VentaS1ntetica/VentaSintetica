"""Generadores de ventas sintéticas con una interfaz común, para compararlos en igualdad de condiciones.

Todos reciben la tabla de ENTRENAMIENTO en formato de negocio (comun.MODELADAS) y
devuelven filas en ese mismo formato, SIN filtrar por reglas.

  Familia                 Generador
  ----------------------  -------------------------------------------------------------
  Referencia (no válida)  CopiaReal          remuestrea filas reales: techo de fidelidad, falla en privacidad
  Sin IA                  BaseIndependiente  cada columna al azar por separado
  Sin IA                  BaseJerarquica     categoría→subcategoría→precio, escrito a mano
  Estadístico             CopulaGaussiana    marginales empíricas + correlación gaussiana
  Profundo (VAE)          TVAEGen            autoencoder variacional para tablas
  Profundo (GAN)          CTGANGen           GAN condicional para tablas (modelo principal)
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

import comun as c


class Generador:
    nombre = "?"
    familia = "?"

    def fit(self, train: pd.DataFrame):
        return self

    def sample(self, n: int, semilla: int) -> pd.DataFrame:
        raise NotImplementedError


# ----------------------------------------------------------------------------
class CopiaReal(Generador):
    nombre, familia = "Copia de filas reales", "Referencia"

    def fit(self, train):
        self.train = train.reset_index(drop=True)
        return self

    def sample(self, n, semilla):
        return self.train.sample(n, replace=True, random_state=semilla).reset_index(drop=True)


class BaseIndependiente(Generador):
    nombre, familia = "Base independiente", "Sin IA"

    def fit(self, train):
        self.train = train
        return self

    def sample(self, n, semilla):
        rng = np.random.default_rng(semilla)
        return pd.DataFrame({col: rng.choice(self.train[col].to_numpy(), n) for col in c.MODELADAS})


class BaseJerarquica(Generador):
    """Una red bayesiana escrita a mano con conocimiento del negocio:
    (categoría, subcategoría) conjuntas → precio | subcategoría → cantidad y descuento | categoría.
    Mes, envío y segmento se toman por separado. Es la línea base difícil de vencer."""
    nombre, familia = "Base jerárquica", "Sin IA"

    def fit(self, train):
        self.train = train.reset_index(drop=True)
        self.por_sub = {k: g["precio_unitario"].to_numpy() for k, g in train.groupby("subcategoria")}
        self.por_cat = {k: g[["cantidad", "descuento"]].to_numpy() for k, g in train.groupby("categoria")}
        return self

    def sample(self, n, semilla):
        rng = np.random.default_rng(semilla)
        t = self.train
        idx = rng.integers(0, len(t), n)
        out = pd.DataFrame({"categoria": t["categoria"].to_numpy()[idx],
                            "subcategoria": t["subcategoria"].to_numpy()[idx]})
        out["precio_unitario"] = [rng.choice(self.por_sub[s]) for s in out["subcategoria"]]
        cd = np.array([self.por_cat[k][rng.integers(len(self.por_cat[k]))] for k in out["categoria"]])
        out["cantidad"], out["descuento"] = cd[:, 0].astype(int), cd[:, 1]
        for col in ("mes", "modalidad_envio", "segmento"):
            out[col] = rng.choice(t[col].to_numpy(), n)
        return out[c.MODELADAS]


class CopulaGaussiana(Generador):
    """Cópula gaussiana con marginales empíricas.

    1. Cada columna se lleva a una normal estándar: el precio por su rango; las
       discretas asignando a cada valor un intervalo de [0,1] del tamaño de su
       frecuencia y tomando un punto al azar dentro (truco de SDV).
    2. Se estima la matriz de correlación de esas normales.
    3. Para generar: se muestrea una normal multivariada con esa correlación y se
       deshace el paso 1.
    Limitación (útil para discutir): solo capta dependencias "monótonas"; la
    relación categoría→subcategoría es nominal y se pierde en parte.
    """
    nombre, familia = "Cópula gaussiana", "Estadístico"
    DISCRETAS = ["mes", "categoria", "subcategoria", "cantidad", "descuento", "modalidad_envio", "segmento"]

    def fit(self, train, semilla=c.SEMILLA):
        rng = np.random.default_rng(semilla)
        self.cols = self.DISCRETAS + ["precio_unitario"]
        self.tablas, Z = {}, []
        for col in self.DISCRETAS:
            frec = train[col].value_counts(normalize=True)          # ordenado por frecuencia
            hi = frec.cumsum().to_numpy()
            lo = np.r_[0.0, hi[:-1]]
            self.tablas[col] = (frec.index.to_numpy(), hi)
            pos = pd.Series(np.arange(len(frec)), index=frec.index)[train[col]].to_numpy()
            u = lo[pos] + (hi[pos] - lo[pos]) * rng.random(len(train))
            Z.append(norm.ppf(np.clip(u, 1e-6, 1 - 1e-6)))
        logp = np.log1p(train["precio_unitario"].to_numpy(float))
        self.logp = np.sort(logp)
        u = (pd.Series(logp).rank(method="average").to_numpy()) / (len(logp) + 1)
        Z.append(norm.ppf(u))
        self.corr = np.corrcoef(np.vstack(Z))
        return self

    def sample(self, n, semilla):
        rng = np.random.default_rng(semilla)
        U = norm.cdf(rng.multivariate_normal(np.zeros(len(self.cols)), self.corr, size=n))
        out = {}
        for j, col in enumerate(self.DISCRETAS):
            valores, hi = self.tablas[col]
            out[col] = valores[np.minimum(np.searchsorted(hi, U[:, j]), len(valores) - 1)]
        out["precio_unitario"] = np.round(np.expm1(np.quantile(self.logp, U[:, -1])), 2)
        df = pd.DataFrame(out)
        df["mes"], df["cantidad"] = df["mes"].astype(int), df["cantidad"].astype(int)
        df["descuento"] = df["descuento"].astype(float)
        return df[c.MODELADAS]


# ----------------------------------------------------------------------------
class TVAEGen(Generador):
    """Autoencoder variacional para tablas (Xu et al., 2019, mismo artículo que CTGAN).
    Usa la MISMA representación que CTGAN (comun.a_modelo) para que la comparación sea justa."""
    nombre, familia = "TVAE", "Profundo (VAE)"
    RUTA = c.MODELOS / "tvae_ventas.pt"
    RUTA_META = c.MODELOS / "tvae_metadatos.json"

    def __init__(self, epocas=300, batch=500, reentrenar=False):
        self.epocas, self.batch, self.reentrenar = epocas, batch, reentrenar
        self.segundos = None

    def fit(self, train_ref):
        """Recibe la tabla de referencia (con fecha), igual que 01_entrenar.py."""
        import torch
        from ctgan import TVAE
        if self.RUTA.exists() and not self.reentrenar:
            self.modelo = TVAE.load(str(self.RUTA))
            self.modelo.set_device(torch.device("cpu"))
            if self.RUTA_META.exists():
                self.segundos = json.loads(self.RUTA_META.read_text(encoding="utf-8"))["segundos_entrenamiento"]
            return self
        torch.manual_seed(c.SEMILLA)
        np.random.seed(c.SEMILLA)
        self.modelo = TVAE(embedding_dim=128, compress_dims=(128, 128), decompress_dims=(128, 128),
                           batch_size=self.batch, epochs=self.epocas, enable_gpu=False, verbose=True)
        t0 = time.perf_counter()
        self.modelo.fit(c.a_modelo(train_ref), discrete_columns=c.DISCRETAS)
        self.segundos = time.perf_counter() - t0
        self.modelo.save(str(self.RUTA))
        self.RUTA_META.write_text(json.dumps({"epocas": self.epocas, "batch": self.batch,
                                              "segundos_entrenamiento": round(self.segundos, 1)}), encoding="utf-8")
        return self

    def sample(self, n, semilla):
        self.modelo.set_random_state(semilla)
        return c.de_modelo(self.modelo.sample(n))


class CTGANGen(Generador):
    """El modelo principal del proyecto, ya entrenado por 01_entrenar.py."""
    nombre, familia = "CTGAN", "Profundo (GAN)"

    def fit(self, train_ref=None):
        self.modelo, self.meta = c.cargar_modelo()
        return self

    def sample(self, n, semilla):
        self.modelo.set_random_state(semilla)
        return c.de_modelo(self.modelo.sample(n))

    def sample_cond(self, n, subcategoria, semilla):
        """Condicionamiento nativo de CTGAN: sube la probabilidad de esa subcategoría (no la garantiza)."""
        self.modelo.set_random_state(semilla)
        return c.de_modelo(self.modelo.sample(n, "subcategoria", subcategoria))


# ----------------------------------------------------------------------------
# Envoltorios: se aplican sobre cualquier generador ya entrenado
# ----------------------------------------------------------------------------
class ConFiltro(Generador):
    """Muestreo con rechazo: genera de más y conserva solo filas que cumplen TODAS las reglas.
    Es lo que hace el producto final (comun.generar_ventas / app_demo.py)."""

    def __init__(self, base: Generador, meta: dict, max_rondas: int = 30):
        self.base, self.meta, self.max_rondas = base, meta, max_rondas
        self.nombre, self.familia = f"{base.nombre} + filtro", base.familia

    def sample(self, n, semilla):
        buenas, validas, total = [], 0, 0
        for r in range(self.max_rondas):
            tasa = validas / total if total else 0.5
            pedir = int((n - validas) / max(tasa, 0.02) * 1.2) + 50
            df = self.base.sample(pedir, semilla * 1000 + r)
            ok = c.reglas(df, self.meta)["todas"].to_numpy()
            total, validas = total + len(df), validas + int(ok.sum())
            buenas.append(df[ok])
            if validas >= n:
                break
        return pd.concat(buenas, ignore_index=True).head(n)


class Adaptador(Generador):
    """Capa de post-procesamiento que REPARA las filas en lugar de descartarlas.

    Es el equivalente tabular de un "adaptador": no reentrena el modelo, corrige su
    salida con conocimiento del catálogo sacado SOLO del entrenamiento.
      1. categoría  := la dueña de la subcategoría (la subcategoría es el dato más específico)
      2. precio     := recortado al rango [mín, máx] observado en esa subcategoría
      3. descuento  := recortado a [0, descuento máximo]
      4. cantidad   := al menos 1
    Ventaja frente al filtro: no tira filas, así que no sesga hacia lo que el modelo
    ya hacía bien. Riesgo: el recorte acumula precios en los bordes del rango.
    """

    def __init__(self, base: Generador, meta: dict, train: pd.DataFrame):
        self.base, self.meta = base, meta
        self.duena = {s: k for k, subs in meta["cat_sub"].items() for s in subs}
        self.rango = train.groupby("subcategoria")["precio_unitario"].agg(["min", "max"])
        self.nombre, self.familia = f"{base.nombre} + adaptador", base.familia
        self.reparadas = 0.0

    def sample(self, n, semilla):
        df = self.base.sample(n, semilla).copy()
        antes = df.copy()
        df["categoria"] = df["subcategoria"].map(self.duena).fillna(df["categoria"])
        lo = df["subcategoria"].map(self.rango["min"])
        hi = df["subcategoria"].map(self.rango["max"])
        df["precio_unitario"] = df["precio_unitario"].clip(lower=lo, upper=hi).round(2)
        df["descuento"] = df["descuento"].clip(0, self.meta["descuento_max"])
        df["cantidad"] = df["cantidad"].clip(lower=1)
        self.reparadas = float((antes[c.MODELADAS] != df[c.MODELADAS]).any(axis=1).mean())
        return df[c.MODELADAS]


class Estratificado(Generador):
    """Modelo híbrido: la PROPORCIÓN de subcategorías se toma del historial (estructura conocida
    del catálogo) y el modelo genera el resto de columnas dentro de cada subcategoría.

    - Si el generador tiene `sample_cond` (CTGAN), se le pide cada subcategoría por separado.
    - Si no (TVAE), se genera un lote grande sin condición y se reparten las filas por subcategoría.
    En ambos casos la fila debe cumplir las reglas y ser de la subcategoría pedida. La categoría
    NO se corrige a mano: si el modelo la genera incoherente, la fila se descarta.
    """

    def __init__(self, base: Generador, meta: dict, train: pd.DataFrame, max_rondas: int = 40):
        self.base, self.meta, self.max_rondas = base, meta, max_rondas
        self.p = train["subcategoria"].value_counts(normalize=True)
        self.nombre, self.familia = f"{base.nombre} estratificado + filtro", base.familia
        self.faltantes = 0

    def _validas(self, df):
        return df[c.reglas(df, self.meta)["todas"].to_numpy()]

    def sample(self, n, semilla):
        rng = np.random.default_rng(semilla)
        falta = dict(zip(self.p.index, rng.multinomial(n, self.p.to_numpy())))
        partes = []
        for r in range(self.max_rondas):
            if not any(k > 0 for k in falta.values()):
                break
            if hasattr(self.base, "sample_cond"):
                for i, (s, k) in enumerate(falta.items()):
                    if k <= 0:
                        continue
                    df = self._validas(self.base.sample_cond(int(k * 1.5) + 20, s, semilla * 1000 + r * 50 + i))
                    df = df[df["subcategoria"] == s].head(k)
                    partes.append(df)
                    falta[s] -= len(df)
            else:
                pendiente = sum(falta.values())
                df = self._validas(self.base.sample(max(5000, pendiente * 20), semilla * 1000 + r))
                for s, grupo in df.groupby("subcategoria"):
                    if falta.get(s, 0) > 0:
                        grupo = grupo.head(falta[s])
                        partes.append(grupo)
                        falta[s] -= len(grupo)
        self.faltantes = sum(falta.values())
        out = pd.concat(partes, ignore_index=True)
        return out.sample(frac=1, random_state=semilla).reset_index(drop=True)

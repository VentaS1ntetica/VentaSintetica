"""Tests automáticos del proyecto: reglas de negocio, exportación, generación y métricas.

  pytest            # ≈10 s; el test con el modelo real se omite si no hay modelo entrenado
"""
import numpy as np
import pandas as pd
import pytest

import comun as c
import generadores as g
import metricas as mt


# ----------------------------------------------------------------------------
# Datos de apoyo
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def train_ref():
    return pd.read_csv(c.DATA / "train.csv")


@pytest.fixture(scope="module")
def train(train_ref):
    return c.de_modelo(c.a_modelo(train_ref))


@pytest.fixture(scope="module")
def meta(train_ref):
    return c.construir_meta(train_ref)


def fila(**cambios):
    base = {"mes": 3, "categoria": "Tecnología", "subcategoria": "Teléfonos", "precio_unitario": 100.0,
            "cantidad": 2, "descuento": 0.2, "modalidad_envio": "Estándar", "segmento": "Consumidor"}
    base.update(cambios)
    return pd.DataFrame([base])


# ----------------------------------------------------------------------------
# Reglas de negocio y subtotal
# ----------------------------------------------------------------------------
def test_subtotal_aplica_descuento():
    df = pd.DataFrame({"precio_unitario": [100.0, 19.99], "cantidad": [3, 1], "descuento": [0.2, 0.0]})
    assert c.calcular_subtotal(df).tolist() == [240.0, 19.99]


def test_fila_valida_cumple_todas_las_reglas(meta):
    assert c.reglas(fila(), meta)["todas"].all()


@pytest.mark.parametrize("cambios, regla", [
    ({"precio_unitario": -5.0}, "precio_en_rango"),
    ({"precio_unitario": 1e7}, "precio_en_rango"),
    ({"cantidad": 0}, "cantidad_valida"),
    ({"descuento": 0.95}, "descuento_en_rango"),
    ({"descuento": -0.1}, "descuento_en_rango"),
    ({"subcategoria": "Sillas"}, "categoria_subcat_coherente"),   # Tecnología / Sillas no existe
])
def test_cada_violacion_se_detecta(meta, cambios, regla):
    r = c.reglas(fila(**cambios), meta)
    assert not r[regla].iloc[0]
    assert not r["todas"].iloc[0]


def test_datos_reales_de_entrenamiento_cumplen_las_reglas(train, meta):
    # Las reglas salen del propio entrenamiento: sus filas deben cumplirlas todas
    assert c.reglas(train, meta)["todas"].all()


# ----------------------------------------------------------------------------
# Transformaciones y exportación
# ----------------------------------------------------------------------------
def test_ida_y_vuelta_al_formato_del_modelo_no_pierde_informacion(train_ref):
    muestra = train_ref.head(200)
    vuelta = c.de_modelo(c.a_modelo(muestra))
    assert np.allclose(vuelta["precio_unitario"], muestra["precio_unitario"], atol=0.005)
    for col in ["categoria", "subcategoria", "cantidad", "modalidad_envio", "segmento"]:
        assert vuelta[col].tolist() == muestra[col].tolist()
    assert vuelta["mes"].tolist() == pd.to_datetime(muestra["fecha"]).dt.month.tolist()


def test_exportar_produce_el_formato_del_sistema_comercial(train):
    out = c.exportar(train.head(300), semilla=1)
    assert list(out.columns) == c.COLUMNAS_EXPORT
    assert out["id_venta"].is_unique
    assert not out.isna().any().any()
    assert (out["es_sintetico"] == "sí").all()
    fechas = pd.to_datetime(out["fecha"], format="%Y-%m-%d")
    assert (fechas.dt.year == c.ANIO_EXPORT).all()
    assert (fechas.dt.month.to_numpy() == train.head(300)["mes"].to_numpy()).all()
    assert np.allclose(out["subtotal"], c.calcular_subtotal(out))


# ----------------------------------------------------------------------------
# Generación con un modelo falso (no necesita entrenar nada)
# ----------------------------------------------------------------------------
class ModeloFalso:
    """Imita la interfaz de CTGAN: devuelve filas reales y rompe la coherencia en la mitad de ellas."""

    def __init__(self, train_ref):
        self.X = c.a_modelo(train_ref).reset_index(drop=True)
        self.rng = np.random.default_rng(0)

    def set_random_state(self, semilla):
        self.rng = np.random.default_rng(semilla)

    def sample(self, n, columna=None, valor=None):
        df = self.X.iloc[self.rng.integers(0, len(self.X), n)].reset_index(drop=True).copy()
        rotas = self.rng.random(n) < 0.5
        df.loc[rotas, "subcategoria"] = "Sillas"
        df.loc[rotas, "categoria"] = "Tecnología"
        return df


def test_generar_ventas_entrega_n_filas_todas_validas(train_ref, meta):
    df, info = c.generar_ventas(ModeloFalso(train_ref), meta, 400, semilla=7)
    assert len(df) == 400
    assert c.reglas(df, meta)["todas"].all()
    assert info["tasa_validez_cruda"] < 1.0          # hubo filas descartadas


def test_generar_ventas_filtra_por_categoria(train_ref, meta):
    df, _ = c.generar_ventas(ModeloFalso(train_ref), meta, 150, categoria="Mobiliario", semilla=7)
    assert len(df) == 150
    assert (df["categoria"] == "Mobiliario").all()


def test_categoria_inexistente_da_error(train_ref, meta):
    with pytest.raises(ValueError):
        c.generar_ventas(ModeloFalso(train_ref), meta, 10, categoria="Juguetes")


# ----------------------------------------------------------------------------
# Generadores de comparación
# ----------------------------------------------------------------------------
def test_base_jerarquica_siempre_cumple_las_reglas(train, meta):
    df = g.BaseJerarquica().fit(train).sample(1000, 3)
    assert c.reglas(df, meta)["todas"].all()


def test_filtro_convierte_un_generador_malo_en_uno_valido(train, meta):
    malo = g.BaseIndependiente().fit(train)               # ~43 % de filas válidas
    df = g.ConFiltro(malo, meta).sample(500, 3)
    assert len(df) == 500
    assert c.reglas(df, meta)["todas"].all()


def test_copula_conserva_las_proporciones_de_categoria(train):
    df = g.CopulaGaussiana().fit(train).sample(5000, 3)
    assert mt.tvd(train["categoria"], df["categoria"]) < 0.03


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def test_tvd_vale_0_si_iguales_y_1_si_disjuntas():
    a = pd.Series(["x", "y", "y"])
    assert mt.tvd(a, a) == 0
    assert mt.tvd(a, pd.Series(["z", "w"])) == 1


@pytest.fixture(scope="module")
def test_real():
    return c.de_modelo(c.a_modelo(pd.read_csv(c.DATA / "test.csv")))


def test_dcr_detecta_copia_de_filas(train, test_real):
    copia = train.sample(500, random_state=2)
    d = mt.dcr(copia, train, test_real)
    assert d["dcr_ratio"] == 0                            # copiar filas = memorizar
    assert d["demasiado_cerca_%"] > 90


def test_dcr_de_filas_nuevas_reales_es_cercano_a_1(train, test_real):
    mitad = len(test_real) // 2
    d = mt.dcr(test_real.iloc[:mitad], train, test_real.iloc[mitad:])
    assert 0.8 < d["dcr_ratio"] < 1.25                    # filas reales no vistas = referencia ideal


def test_tstr_con_datos_reales_supera_al_azar(train):
    entreno, prueba = train.iloc[:6000], train.iloc[6000:]
    t = mt.tstr(entreno, prueba)
    assert t["f1"] > 0.4 and t["r2"] > 0.3


# ----------------------------------------------------------------------------
# Integración con el modelo real (se omite si no está entrenado)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not c.RUTA_MODELO.exists(), reason="no hay modelo entrenado")
def test_modelo_real_genera_ventas_validas():
    modelo, meta = c.cargar_modelo()
    df, info = c.generar_ventas(modelo, meta, 300, semilla=c.SEMILLA)
    assert len(df) == 300
    assert list(df.columns) == c.COLUMNAS_EXPORT
    assert c.reglas(df, meta)["todas"].all()
    assert info["tasa_validez_cruda"] > 0.8


# ----------------------------------------------------------------------------
# Métricas de texto (BLEU / ROUGE), del rubro y adaptador
# ----------------------------------------------------------------------------
import metricas_texto as mtx  # noqa: E402


def test_frases_tienen_8_campos_en_orden(train):
    f = mtx.frases(train.head(5), mtx.cortes_precio(train))
    assert all(len(x.split(" ")) >= 8 for x in f)
    assert f[0].startswith("categoria=")
    assert mtx.tokens(train.head(5), mtx.cortes_precio(train)).shape == (5, 8)


def test_bleu_y_rouge_valen_1_contra_si_mismos(train):
    tok = mtx.tokens(train.head(400), mtx.cortes_precio(train))
    assert mtx.bleu(tok, tok)["BLEU-4"] == pytest.approx(1.0)
    assert mtx.rouge_n(tok, tok, 2) == pytest.approx(1.0)
    assert mtx.rouge_l(tok, tok) == pytest.approx(1.0)


def test_bleu_baja_con_columnas_independientes(train, test_real):
    m_real = mtx.metricas_texto(train.sample(1500, random_state=1), test_real, train)
    m_ind = mtx.metricas_texto(g.BaseIndependiente().fit(train).sample(1500, 1), test_real, train)
    assert m_ind["BLEU-4 ↑"] < m_real["BLEU-4 ↑"]
    assert m_ind["Términos inventados_% ↓"] > 5 > m_real["Términos inventados_% ↓"]


def test_adaptador_repara_sin_descartar_filas(train, meta):
    ad = g.Adaptador(g.BaseIndependiente().fit(train), meta, train)
    df = ad.sample(800, 3)
    assert len(df) == 800                                  # no tira filas, a diferencia del filtro
    assert c.reglas(df, meta)["todas"].all()
    assert ad.reparadas > 0.3                              # columnas independientes: hay mucho que reparar

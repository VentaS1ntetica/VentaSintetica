"""Crea data/ventas_referencia.csv (el esquema de 10 columnas de la propuesta).

  python 00_datos.py --fuente piloto                         # 3.000 filas simuladas, semilla fija
  python 00_datos.py --fuente superstore --archivo RUTA.csv  # Superstore real (Tableau)
  python 00_datos.py --fuente superstore --archivo RUTA.csv --muestra 2000
"""
import argparse

import numpy as np
import pandas as pd

import comun as c

# ---------------------------------------------------------------- piloto simulado
CATALOGO = {  # categoria: (peso, {subcategoria: (peso, precio mediano, sigma log)})
    "Mobiliario": (0.21, {"Sillas": (0.30, 180, 0.55), "Mesas": (0.15, 420, 0.60),
                          "Libreros": (0.25, 260, 0.50), "Decoración": (0.30, 45, 0.50)}),
    "Suministros de oficina": (0.60, {"Carpetas": (0.25, 15, 0.60), "Papel": (0.20, 18, 0.50),
                                      "Arte": (0.10, 9, 0.50), "Almacenamiento": (0.10, 45, 0.60),
                                      "Etiquetas": (0.07, 12, 0.40), "Sobres": (0.06, 14, 0.40),
                                      "Sujetadores": (0.06, 8, 0.40), "Insumos": (0.06, 30, 0.60),
                                      "Electrodomésticos": (0.10, 80, 0.70)}),
    "Tecnología": (0.19, {"Teléfonos": (0.38, 230, 0.60), "Accesorios": (0.38, 55, 0.70),
                          "Máquinas": (0.15, 420, 0.80), "Copiadoras": (0.09, 1100, 0.40)}),
}
DESC = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8]
P_DESC = {"Mobiliario": [.45, .05, .25, .10, .07, .04, .03, .01],
          "Suministros de oficina": [.70, .02, .22, .03, .01, .01, .005, .005],
          "Tecnología": [.75, .05, .17, .02, .005, .003, .001, .001]}
P_CANT = {"Suministros de oficina": [.18, .24, .20, .14, .10, .06, .04, .03, .01],
          "Mobiliario": [.30, .30, .18, .10, .06, .03, .02, .005, .005],
          "Tecnología": [.30, .30, .18, .10, .06, .03, .02, .005, .005]}
ENVIOS = (["Estándar", "Segunda clase", "Primera clase", "Mismo día"], [.60, .20, .15, .05])
SEGMENTOS = (["Consumidor", "Corporativo", "Oficina en casa"], [.52, .30, .18])
P_MES = np.array([.05, .05, .07, .07, .07, .08, .07, .08, .11, .09, .13, .13])


def _p(v):
    v = np.asarray(v, dtype=float)
    return v / v.sum()


def simular_piloto(n: int, semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    cats = list(CATALOGO)
    filas = []
    for cat in rng.choice(cats, size=n, p=_p([CATALOGO[k][0] for k in cats])):
        subs = CATALOGO[cat][1]
        nombres = list(subs)
        sub = rng.choice(nombres, p=_p([subs[s][0] for s in nombres]))
        _, mediana, sigma = subs[sub]
        precio = max(0.99, round(float(rng.lognormal(np.log(mediana), sigma)), 2))
        filas.append({
            "mes": int(rng.choice(np.arange(1, 13), p=_p(P_MES))),
            "categoria": cat, "subcategoria": sub, "precio_unitario": precio,
            "cantidad": int(rng.choice(np.arange(1, 10), p=_p(P_CANT[cat]))),
            "descuento": float(rng.choice(DESC, p=_p(P_DESC[cat]))),
            "modalidad_envio": str(rng.choice(ENVIOS[0], p=_p(ENVIOS[1]))),
            "segmento": str(rng.choice(SEGMENTOS[0], p=_p(SEGMENTOS[1]))),
        })
    df = pd.DataFrame(filas)
    dias = pd.to_datetime(pd.DataFrame({"year": 2025, "month": df["mes"], "day": 1})).dt.days_in_month
    df["fecha"] = pd.to_datetime(pd.DataFrame({
        "year": 2025, "month": df["mes"], "day": (rng.random(n) * dias).astype(int) + 1})).dt.strftime("%Y-%m-%d")
    return df


# ---------------------------------------------------------------- Superstore real
TRAD = {
    "category": {"Furniture": "Mobiliario", "Office Supplies": "Suministros de oficina", "Technology": "Tecnología"},
    "sub_category": {"Bookcases": "Libreros", "Chairs": "Sillas", "Furnishings": "Decoración", "Tables": "Mesas",
                     "Appliances": "Electrodomésticos", "Art": "Arte", "Binders": "Carpetas", "Envelopes": "Sobres",
                     "Fasteners": "Sujetadores", "Labels": "Etiquetas", "Paper": "Papel",
                     "Storage": "Almacenamiento", "Supplies": "Insumos", "Accessories": "Accesorios",
                     "Copiers": "Copiadoras", "Machines": "Máquinas", "Phones": "Teléfonos"},
    "ship_mode": {"Standard Class": "Estándar", "Second Class": "Segunda clase",
                  "First Class": "Primera clase", "Same Day": "Mismo día"},
    "segment": {"Consumer": "Consumidor", "Corporate": "Corporativo", "Home Office": "Oficina en casa"},
}


def leer_superstore(ruta: str) -> pd.DataFrame:
    if ruta.lower().endswith((".xls", ".xlsx")):
        raw = pd.read_excel(ruta)  # requiere openpyxl (xlsx) o xlrd (xls)
    else:
        try:
            raw = pd.read_csv(ruta, encoding="utf-8")
        except UnicodeDecodeError:
            raw = pd.read_csv(ruta, encoding="latin-1")  # la copia de Kaggle viene en windows-1252
    raw.columns = [x.strip().lower().replace("-", "_").replace(" ", "_") for x in raw.columns]
    necesarias = ["order_date", "category", "sub_category", "sales", "quantity", "discount", "ship_mode", "segment"]
    falta = [x for x in necesarias if x not in raw.columns]
    if falta:
        raise SystemExit(f"Faltan columnas en el archivo: {falta}. Columnas encontradas: {list(raw.columns)}")
    df = pd.DataFrame()
    for col, mapa in TRAD.items():
        desconocidos = set(raw[col].dropna().unique()) - set(mapa)
        if desconocidos:
            raise SystemExit(f"Valores sin traducción en '{col}': {desconocidos}. Agrégalos a TRAD en 00_datos.py")
        df[col] = raw[col].map(mapa)
    fecha = pd.to_datetime(raw["order_date"], errors="coerce")
    quantity = pd.to_numeric(raw["quantity"], errors="coerce")
    discount = pd.to_numeric(raw["discount"], errors="coerce")
    sales = pd.to_numeric(raw["sales"], errors="coerce")
    out = pd.DataFrame({
        "fecha": fecha.dt.strftime("%Y-%m-%d"),
        "categoria": df["category"], "subcategoria": df["sub_category"],
        # En Superstore, Sales ya incluye el descuento: precio = Sales / (Cantidad * (1 - Descuento))
        "precio_unitario": (sales / (quantity * (1 - discount))).round(2),
        "cantidad": quantity, "descuento": discount.round(2),
        "modalidad_envio": df["ship_mode"], "segmento": df["segment"],
    })
    out = out.dropna()
    out = out[(out["precio_unitario"] > 0) & (out["cantidad"] >= 1) & (out["descuento"] >= 0) & (out["descuento"] < 1)]
    out["cantidad"] = out["cantidad"].astype(int)
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", choices=["piloto", "superstore"], default="piloto")
    ap.add_argument("--archivo", help="Ruta del Superstore (csv/xls/xlsx)")
    ap.add_argument("--filas", type=int, default=3000, help="Filas del piloto simulado")
    ap.add_argument("--muestra", type=int, default=None, help="Muestra aleatoria del Superstore (ej. 2000)")
    ap.add_argument("--semilla", type=int, default=c.SEMILLA)
    a = ap.parse_args()

    if a.fuente == "piloto":
        df = simular_piloto(a.filas, a.semilla)
    else:
        if not a.archivo:
            raise SystemExit("Indica --archivo con la ruta del Superstore")
        df = leer_superstore(a.archivo)
        if a.muestra and a.muestra < len(df):
            df = df.sample(a.muestra, random_state=a.semilla).reset_index(drop=True)

    df = df.sort_values("fecha").reset_index(drop=True)
    df["id_venta"] = [f"V-{i:05d}" for i in range(1, len(df) + 1)]
    df["subtotal"] = c.calcular_subtotal(df)
    df = df[c.COLUMNAS_REFERENCIA]
    destino = c.DATA / "ventas_referencia.csv"
    df.to_csv(destino, index=False, encoding="utf-8")
    print(f"OK -> {destino}  ({len(df)} filas x {df.shape[1]} columnas)")
    print(df.head(5).to_string(index=False))
    print("\nFilas por categoría:\n", df["categoria"].value_counts().to_string())


if __name__ == "__main__":
    main()

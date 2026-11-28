"""Entrena CTGAN con la tabla de ventas de referencia (80 % entrenamiento / 20 % evaluación).

  python 01_entrenar.py                      # 1000 épocas, batch 500 (config elegida en 05_ajustar.py), CPU ~12 min
  python 01_entrenar.py --epocas 20          # prueba rápida para verificar que todo corre
  python 01_entrenar.py --epocas 500 --gpu   # en Colab con GPU
"""
import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from ctgan.synthesizers.ctgan import Discriminator
from sklearn.model_selection import train_test_split

import comun as c

PAC = 10
EMBEDDING = 128
CAPAS = (256, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default=str(c.DATA / "ventas_referencia.csv"))
    ap.add_argument("--epocas", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=500, help="Debe ser múltiplo de 10 (PAC)")
    ap.add_argument("--muestra", type=int, default=None, help="Usar solo N filas (ej. 1500)")
    ap.add_argument("--semilla", type=int, default=c.SEMILLA)
    ap.add_argument("--gpu", action="store_true", help="Usar GPU si hay (Colab)")
    a = ap.parse_args()
    assert a.batch % PAC == 0, "batch debe ser múltiplo de 10"

    df = pd.read_csv(a.datos)
    falta = set(c.COLUMNAS_REFERENCIA) - set(df.columns)
    if falta:
        raise SystemExit(f"Al CSV le faltan columnas: {sorted(falta)}")
    df = df.dropna().drop_duplicates(subset="id_venta")
    if a.muestra and a.muestra < len(df):
        df = df.sample(a.muestra, random_state=a.semilla)

    # Partición 80/20: el 20 % queda aparte y NO se usa para entrenar
    train, test = train_test_split(df, test_size=0.2, random_state=a.semilla, stratify=df["categoria"])
    train.to_csv(c.DATA / "train.csv", index=False)
    test.to_csv(c.DATA / "test.csv", index=False)
    print(f"Filas: total={len(df)}  entrenamiento={len(train)}  evaluación={len(test)}")

    batch = min(a.batch, max(PAC, (len(train) // PAC) * PAC))
    torch.manual_seed(a.semilla)
    np.random.seed(a.semilla)

    modelo = CTGAN(
        embedding_dim=EMBEDDING,          # ruido z de 128 dimensiones
        generator_dim=CAPAS,              # 2 capas residuales de 256
        discriminator_dim=CAPAS,          # 2 capas lineales de 256
        pac=PAC,                          # PacGAN: el discriminador ve 10 filas a la vez
        batch_size=batch,
        epochs=a.epocas,
        generator_lr=2e-4, discriminator_lr=2e-4,
        generator_decay=1e-6, discriminator_decay=1e-6,
        discriminator_steps=1,
        log_frequency=True,               # muestreo de categorías por log-frecuencia (ayuda a las raras)
        verbose=True,
        enable_gpu=a.gpu,
    )

    X = c.a_modelo(train)
    t0 = time.perf_counter()
    modelo.fit(X, discrete_columns=c.DISCRETAS)
    seg = time.perf_counter() - t0

    modelo.save(str(c.RUTA_MODELO))
    modelo.loss_values.to_csv(c.SALIDA / "curva_perdidas.csv", index=False)

    # Resumen de arquitectura real (lo que se explica en la sustentación)
    dim_datos = modelo._transformer.output_dimensions
    dim_cond = modelo._data_sampler.dim_cond_vec()
    p_gen = sum(p.numel() for p in modelo._generator.parameters())
    p_dis = sum(p.numel() for p in Discriminator(dim_datos + dim_cond, CAPAS, PAC).parameters())
    modos = next(i.output_dimensions - 1 for i in modelo._transformer._column_transform_info_list
                 if i.column_name == "precio_log")
    print("\n=== ARQUITECTURA ENTRENADA ===")
    print(f"Dimensión de la fila transformada : {dim_datos}   (precio: 1 valor + {modos} modos GMM; resto one-hot)")
    print(f"Vector condicional                : {dim_cond}")
    print(f"Generador     : entrada {EMBEDDING}+{dim_cond} -> Res(256) -> Res(256) -> Linear({dim_datos})  | {p_gen:,} parámetros")
    print(f"Discriminador : entrada ({dim_datos}+{dim_cond})x{PAC} -> 256 -> 256 -> 1 (LeakyReLU 0.2, Dropout 0.5) | {p_dis:,} parámetros")
    print(f"Entrenamiento : {a.epocas} épocas, batch {batch}, {seg:.1f} s ({seg/60:.1f} min)")

    meta = c.construir_meta(train)
    meta.update({
        "epocas": a.epocas, "batch": batch, "filas_train": len(train), "filas_test": len(test),
        "segundos_entrenamiento": round(seg, 1), "dim_datos": int(dim_datos), "dim_cond": int(dim_cond),
        "params_generador": int(p_gen), "params_discriminador": int(p_dis), "modos_precio": int(modos),
        "dispositivo": str(modelo._device), "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
    })
    c.RUTA_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModelo guardado en {c.RUTA_MODELO}")


if __name__ == "__main__":
    main()

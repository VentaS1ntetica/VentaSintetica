<div align="center">

# 🧪 Ventas sintéticas con modelos generativos

**Generador de ventas realistas para probar sistemas comerciales sin exponer datos reales**

*Comercial Andina · ISIA-119 · Grupo 2*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![CTGAN](https://img.shields.io/badge/CTGAN-0.13-6f42c1)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-22%20passing-2ea44f?logo=pytest&logoColor=white)
![CPU](https://img.shields.io/badge/entrena%20en-CPU-555)

[Resumen](#-resumen) ·
[Resultados](#-resultados) ·
[Instalación](#-instalación) ·
[Uso](#-uso) ·
[Cómo se evalúa](#-cómo-se-evalúa) ·
[Hallazgos](#-hallazgos) ·
[Privacidad](#-escenario-de-privacidad) ·
[Estructura](#-estructura-del-proyecto)

</div>

---

## ✨ Resumen

El proyecto entrena modelos generativos para tablas con un historial de ventas y produce **ventas nuevas que siguen los mismos patrones, sin copiar ninguna real**. El archivo resultante se importa directamente al sistema comercial para hacer pruebas.

No se limita a usar un modelo: **compara cuatro familias generativas** con el mismo protocolo, con las métricas de los **tres ejes** de calidad de los datos sintéticos.

| | Pregunta | Métrica |
|:-:|---|---|
| 🎯 **Fidelidad** | ¿Se parecen a las ventas reales? | Reglas de negocio, KS del precio, TVD |
| 🛠️ **Utilidad** | ¿Sirven para entrenar modelos que funcionen con datos reales? | TSTR (*Train on Synthetic, Test on Real*) |
| 🔒 **Privacidad** | ¿Copian ventas del historial? | Coincidencias exactas, DCR (*Distance to Closest Record*) |

```mermaid
flowchart LR
    A[(Historial de ventas<br/>Superstore · 10.194 filas)] --> B[00_datos.py<br/>esquema de 10 columnas]
    B --> C{Partición}
    C -->|80 %| D[Entrenamiento]
    C -->|20 %| E[Test<br/>nunca visto]
    D -->|90 / 10| F[05_ajustar.py<br/>ajuste con validación]
    F --> G[01_entrenar.py<br/>CTGAN · TVAE]
    G --> H[Muestreo +<br/>filtro de reglas]
    H --> I[📄 CSV sintético<br/>es_sintetico = sí]
    H --> J[03 · 04 · 06<br/>evaluación en test]
    E --> J
    I --> K[🖥️ app_demo.py]
```

---

## 📊 Resultados

<!-- AUTO-GENERATED: salida/semillas_resumen.csv (06_semillas.py) — media ± desviación de 3 semillas de entrenamiento, evaluado en test -->
| Métrica | Base jerárquica<br/><sub>sin IA</sub> | **TVAE**<br/><sub>VAE</sub> | **CTGAN**<br/><sub>GAN</sub> |
|---|:-:|:-:|:-:|
| Cumple todas las reglas ↑ | 100 % | **95,4 ± 0,7 %** | 92,9 ± 0,9 % |
| TVD entre pares de columnas ↓ | 0,085 | **0,145 ± 0,015** | 0,188 ± 0,018 |
| TVD por columna ↓ | 0,032 | **0,071 ± 0,010** | 0,108 ± 0,012 |
| KS del precio por categoría ↓ | 0,047 | 0,082 ± 0,017 | 0,093 ± 0,021 |
| Error del precio mediano por subcategoría ↓ | 0,125 | 0,262 ± 0,035 | 0,253 ± 0,020 |
| TSTR F1 (predecir categoría) ↑ | 0,510 | 0,474 ± 0,026 | 0,478 ± 0,005 |
| TSTR R² (predecir precio) ↑ | 0,486 | **0,467 ± 0,006** | 0,443 ± 0,016 |
| DCR ratio (1 = no memoriza) | 1,000 | 1,000 | 1,004 |
| Tiempo de entrenamiento (CPU) | 0 s | **3,4 min** | 11,7 min |
<!-- END AUTO-GENERATED -->

<sub>En negrita, el mejor de los dos modelos profundos cuando la diferencia supera el ruido entre semillas (|diferencia| > 2 errores estándar). En las demás filas, los dos empatan.</sub>

<details>
<summary><b>Otros generadores comparados</b> (cópula gaussiana, base independiente, variantes con filtro y estratificadas)</summary>

<!-- AUTO-GENERATED: salida/comparacion_modelos.csv (04_comparar.py) — media de 3 semillas de muestreo -->
| Generador | Reglas | TVD pares ↓ | TSTR F1 ↑ | TSTR R² ↑ | DCR |
|---|:-:|:-:|:-:|:-:|:-:|
| Base independiente (cada columna al azar) | 43,5 % | 0,114 | 0,256 | −0,055 | 1,06 |
| Cópula gaussiana | 45,6 % | 0,113 | 0,319 | 0,157 | 1,04 |
| Copia de filas reales *(solo referencia)* | 100 % | 0,081 | 0,504 | 0,473 | **0 ⚠️** |
<!-- END AUTO-GENERATED -->

La tabla completa, con las 11 variantes, está en `salida/comparacion_modelos.csv`, y el gráfico en `salida/grafico_comparacion.png`.
</details>

<p align="center">
  <img src="salida/grafico_comparacion.png" alt="Comparación de generadores en seis métricas" width="100%">
</p>

---

## 🚀 Instalación

> **Requisitos:** Python 3.11 o superior (probado en 3.14) y unos 2 GB de disco. **No necesita GPU:** el entrenamiento más pesado usa ~0,5 GB de RAM.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

<!-- AUTO-GENERATED: requirements.txt -->
| Paquete | Para qué |
|---|---|
| `torch` (CPU) | Redes neuronales; se instala aparte |
| `ctgan==0.13.0` | Modelos CTGAN y TVAE |
| `pandas`, `numpy`, `scipy` | Datos y estadística |
| `scikit-learn` | Partición de datos, TSTR y DCR |
| `matplotlib` | Gráficos |
| `streamlit` | Demo con formulario |
| `pytest` | Tests automáticos |
| `openpyxl` / `xlrd` *(opcionales)* | Leer el Superstore en `.xlsx` / `.xls` |
<!-- END AUTO-GENERATED -->

> [!IMPORTANT]
> Un modelo guardado solo se puede cargar con las **mismas versiones** de `ctgan` y `torch` con que se entrenó.

---

## 🧭 Uso

### Flujo principal

<!-- AUTO-GENERATED: argumentos de argparse de cada script -->
| Paso | Comando | Opciones |
|:-:|---|---|
| **1** | `python 00_datos.py --fuente superstore --archivo data\sample_-_superstore.xls` | `--fuente piloto\|superstore` · `--filas 3000` · `--muestra N` · `--semilla 42` |
| **2** | `python 01_entrenar.py` | `--epocas 1000` · `--batch 500` (múltiplo de 10) · `--muestra N` · `--gpu` |
| **3** | `python 03_evaluar.py` | `--n` (por defecto, el tamaño del test) |
| **4** | `python 02_generar.py --n 500` | `--categoria "Tecnología"` · `--semilla N` · `--salida RUTA` |
| **5** | `streamlit run app_demo.py` | Demo: genera con CTGAN o TVAE y descarga el CSV; pestaña para comparar los dos datasets lado a lado con todas las métricas |

### Análisis y reproducibilidad

| | Comando | Opciones | Tiempo (CPU) |
|:-:|---|---|:-:|
| **A** | `python 04_comparar.py` | `--semillas 3` · `--n` · `--epocas-tvae 300` · `--reentrenar-tvae` | ~3 min |
| **B** | `python 05_ajustar.py` | `--solo CTGAN-C TVAE-B` · `--resumen` · `--final "CTGAN-D b500 e1000"` | ~1 h 45 min |
| **C** | `python 06_semillas.py` | `--resumen` | ~35 min |
| **D** | `python 07_texto_y_rubro.py` | `--semillas 3` · `--n` | ~1 min |
| **E** | `pytest` | — | ~6 s |
<!-- END AUTO-GENERATED -->

> [!TIP]
> Los pasos **B** y **C** guardan el avance tras cada modelo: si se interrumpen, al volver a ejecutarlos continúan donde quedaron.

---

## 🔬 Cómo se evalúa

- **Sin trampas con el test:** el 20 % del historial se separa antes de entrenar y **solo se usa para la evaluación final**. Los hiperparámetros se eligen con una **validación** aparte (10 % del entrenamiento), con un criterio fijado **antes** de ver resultados: el ranking promedio en 7 métricas.
- **Reglas de negocio:**
  - precio dentro del rango de su categoría;
  - cantidad entera ≥ 1;
  - descuento dentro del máximo histórico;
  - subcategoría coherente con la categoría.
- **Fidelidad:**
  - **KS:** diferencia entre las distribuciones del precio;
  - **TVD:** diferencia entre proporciones, por columna y en los 21 pares de columnas.
- **Utilidad (TSTR):** se entrena un Random Forest **solo con datos sintéticos** y se prueba **con datos reales**. El techo de referencia es entrenarlo con datos reales.
- **Privacidad (DCR):** para cada fila sintética se busca la venta del historial más parecida y se compara con lo que ocurre con ventas reales nuevas:
  - **ratio ≈ 1:** no memoriza;
  - **ratio ≪ 1:** copia.
- **Texto (BLEU / ROUGE):** cada venta se escribe como una frase de campos en orden fijo (`categoria=… subcategoria=… precio=p7 …`, con el precio en deciles del entrenamiento). *BLEU-4* mide qué parte de lo generado existe en ventas reales (precisión), *ROUGE-n* qué parte de lo real se reproduce (cobertura), *ROUGE-L* el parecido con la venta real más cercana y *Distinct-4* la variedad (`metricas_texto.py`).
- **Métrica del rubro:** equivalente al *clinical term recall* de medicina o al *technical wording recall* de detección de engaños. Los "términos" son combinaciones que un analista de ventas reconoce: catálogo (categoría·subcategoría), precio de cada subcategoría, descuento por subcategoría, envío·segmento y estacionalidad. Se reportan el *recall* (términos reales que aparecen) y el porcentaje de filas con *términos inventados*.
- **Adaptador:** capa de post-procesamiento que **repara** las filas en lugar de descartarlas (categoría deducida de la subcategoría, precio recortado al rango de su subcategoría). Se compara con la salida cruda y con el filtro (`generadores.Adaptador`).
- **Robustez:** cada modelo se entrena con 3 semillas, y una diferencia solo se da por buena si supera la variación entre semillas.
- **Prueba funcional:** el CSV exportado se vuelve a leer y se valida como lo haría el sistema comercial: columnas, ausencia de nulos, IDs únicos, subtotal y reglas al 100 %.

---

## 💡 Hallazgos

1. **Una línea base bien diseñada gana.** La base jerárquica (categoría → subcategoría → precio, escrita a mano) supera a los modelos profundos en fidelidad y utilidad. En datos con estructura simple como Superstore, el conocimiento del negocio rinde mucho. Los modelos profundos se justifican cuando las dependencias son muchas o desconocidas.
2. **TVAE ≥ CTGAN.** TVAE es mejor o igual en todas las métricas y entrena unas 3,4 veces más rápido. La diferencia se mantiene con 3 semillas.
3. **El ajuste de hiperparámetros mejoró mucho a CTGAN.** Con batch 500 y 1.000 épocas, en lugar de batch 100 y 300 épocas, las reglas pasan de 86 % a 94 %, el error del precio baja un 61 % y el entrenamiento tarda la mitad.
4. **El condicionamiento de CTGAN no funciona.** Al pedirle una subcategoría, solo ~6 % de las filas son de esa subcategoría, con cualquier configuración. Por eso el producto usa **muestreo por rechazo**: genera de más y descarta lo que no cumple las reglas.
5. **Ningún modelo memoriza.** DCR ≈ 1 y coincidencias exactas ≈ 0 %. La "copia de filas reales" da DCR = 0, que es justo el caso que la métrica debe detectar.
6. **La cópula gaussiana no capta relaciones entre categorías sin orden** (por ejemplo, categoría y subcategoría): solo el 46 % de sus filas son coherentes.
7. **BLEU/ROUGE muestran un balance entre precisión y variedad.** TVAE tiene el BLEU-4 más alto (0,96, igual que las filas reales), pero su Distinct-4 (0,24) queda por debajo del real (0,30): genera combinaciones reales, aunque más repetidas. CTGAN es más variado (0,38) e inventa algo más (2,4 % de filas con términos inexistentes frente a 1,3 % de TVAE). En ROUGE-2 la base jerárquica (0,92) iguala a las filas reales y supera a los dos modelos (~0,83).
8. **El adaptador ayuda poco a los modelos buenos y no salva a los malos.** En TVAE y CTGAN repara entre el 6 % y el 10 % de las filas y queda a la par del filtro (TSTR F1 0,47 frente a 0,45 en TVAE). En la cópula repara el 58 % de las filas y el R² cae a 0,09: post-procesar no reemplaza a un modelo que aprendió mal las relaciones.

---

## 🔒 Escenario de privacidad

El proyecto usa **Superstore**, un conjunto **público**, como sustituto de los datos de la empresa: permite publicar los resultados y repetir el experimento sin exponer información confidencial. El caso real es otro: *Comercial Andina* necesita datos para probar su sistema y **no puede entregar sus ventas a desarrolladores o proveedores externos**.

El protocolo se aplica **sin cambios** cuando el modelo se entrena con los datos reales:

1. El modelo se entrena **dentro de la empresa**, y solo sale el CSV sintético, marcado `es_sintetico = sí`.
2. Antes de entregar un archivo se verifica que **no copie ventas**: coincidencias exactas ≈ 0 % y DCR ≈ 1.
3. Con Superstore, todos los generadores pasan esta prueba (DCR entre 1,00 y 1,06).

> [!NOTE]
> **Límite declarado:** el DCR detecta filas copiadas, pero no es una garantía formal. Si los datos fueran de **personas**, habría que entrenar con **privacidad diferencial** (p. ej., DP-SGD).

---

## 📁 Estructura del proyecto

```text
proyecto_ctgan/
├── 00_datos.py          # Prepara el historial con el esquema de 10 columnas (piloto o Superstore)
├── 01_entrenar.py       # Entrena CTGAN (partición 80/20) y guarda modelo y metadatos
├── 02_generar.py        # Genera N ventas válidas y las exporta a CSV
├── 03_evaluar.py        # Evaluación en test, prueba funcional y rendimiento
├── 04_comparar.py       # Compara familias generativas con las mismas métricas
├── 05_ajustar.py        # Ajuste de hiperparámetros con validación
├── 06_semillas.py       # Robustez con 3 semillas de entrenamiento
├── app_demo.py          # Demo con Streamlit
├── comun.py             # Esquema, transformaciones, reglas, exportación y muestreo por rechazo
├── metricas.py          # Fidelidad, utilidad (TSTR) y privacidad (DCR)
├── generadores.py       # Interfaz fit/sample: bases, cópula, TVAE, CTGAN, filtro y estratificado
├── tests/
│   └── test_proyecto.py # 22 tests automáticos
├── data/                # Historial, train.csv y test.csv
├── modelos/             # Modelo principal, respaldo del original, ajuste/ y semillas/
└── salida/              # Resultados (CSV), gráficos (PNG) y evidencias (TXT)
```

<details>
<summary><b>📂 Evidencias en <code>salida/</code></b></summary>

| Archivo | Contenido | Lo genera |
|---|---|---|
| `informe_evaluacion.csv` · `evidencia_03_evaluacion.txt` | Evaluación en test, prueba funcional 7/7 y rendimiento | `03_evaluar.py` |
| `comparacion_modelos.csv` · `comparacion_desviacion.csv` · `evidencia_04_comparacion.txt` | 11 generadores × 3 semillas de muestreo | `04_comparar.py` |
| `ajuste_resultados.csv` · `evidencia_05_ajuste.txt` | 9 configuraciones, con ranking, tiempo y RAM | `05_ajustar.py` |
| `semillas_resultados.csv` · `semillas_resumen.csv` · `evidencia_06_semillas.txt` | Media ± desviación entre semillas y prueba de diferencias | `06_semillas.py` |
| `grafico_comparacion.png` · `grafico_perdidas.png` · `grafico_precio_por_categoria.png` | Gráficos | `04` y `03` |
| `ventas_prueba_500.csv` · `ventas_sinteticas.csv` | Archivos sintéticos de ejemplo | `03` y `02` |

</details>

<details>
<summary><b>⚙️ Notas técnicas</b></summary>

- **Configuración elegida:** CTGAN con batch 500, 1.000 épocas y red de 256×256 (~12 min en CPU), y TVAE con batch 100 y 300 épocas (~3 min). El modelo anterior de CTGAN (batch 100, 300 épocas) está en `modelos/ctgan_ventas_original.pt`.
- **Con pocas filas (~2.000):** usa `--batch 100`; con batch 500 hay muy pocos pasos por época.
- **`--gpu`:** solo sirve en Colab. Después copia `modelos/` y `data/` a tu PC.
- **El precio se modela como `log1p(precio)`:** los precios van de ~1 a ~4.000 y el logaritmo estabiliza el rango.
- **Qué no aprende el modelo:** el ID, el día exacto y el subtotal se calculan al exportar.

</details>

---

<div align="center">
<sub>Proyecto académico · ISIA-119 · Grupo 2 · Datos: Superstore (Tableau, público)</sub>
</div>

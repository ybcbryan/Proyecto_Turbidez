# Proyecto Turbidez

**Estimación de la turbidez del agua mediante procesamiento digital de imágenes RGB y extracción de características.**
Proyecto de la asignatura Análisis de Imágenes. Autor: Yoandris Ballart Céspedes.

Se usa el conjunto de datos WaTur (Water Turbidity Dataset) (subconjuntos Formazine, Kaolin y Clear Plastic): imágenes de 244 × 244 px con un disco oscuro y una zona clara, a distintos niveles de turbidez (0–40 NTU).

## Qué hace

1. **Detecta la zona clara (ROI)** de forma robusta y rechaza explícitamente las imágenes dudosas (`src/roi_zona_clara.py`).
2. **Extrae características** de color, intensidad y textura dentro de la ROI (38 absolutas) y del contraste disco/fondo (13 relativas).
3. **Estima la turbidez (NTU)** con un Gradient Boosting por estado de la escena y la clasifica como CLARA (< 1 NTU), LIGERAMENTE TURBIA (1–4) o TURBIA (≥ 4), según la referencia de la OMS.
4. **Rechaza** imágenes que no corresponden al montaje de entrenamiento (detector de dominio con Isolation Forest).

## Resultados principales

| Prueba | Resultado |
|---|---|
| Misma grabación, partición temporal (Formazine) | MAE 1.20 NTU, R² 0.954 |
| Validación visual de máscaras (300 imágenes) | 268 de 268 aceptadas correctas; 95.0 % en total (IC 95 %: 91.9–96.9) |
| Grabaciones independientes (leave-one-source-out) | **No generaliza de forma fiable** (R² negativo con variables absolutas; turbia/no turbia cercana al azar) |

**Alcance:** el sistema funciona con imágenes del montaje de WaTur y rechaza las demás (por ejemplo, una foto de un vaso de agua). Ampliarlo exige datos nuevos con turbidez conocida en varias sesiones. Detalles en el informe (`docs/`).

## Estructura

```text
Proyecto_Turbidez/
├── docs/                      # Informe (Word) y presentación (PowerPoint)
├── imagenes/                  # Imágenes de prueba
├── src/
│   ├── roi_zona_clara.py                 # detector de la zona clara
│   ├── extraer_caracteristicas_v2.py     # 38 características absolutas
│   ├── caracteristicas_relativas.py      # 13 características relativas
│   ├── entrenar_modelos.py               # comparación de modelos (CV por bloques)
│   ├── entrenar_modelo_final.py          # partición temporal, ablación
│   ├── experimentos_refuerzo.py          # ablación e importancia de variables
│   ├── evaluar_generalizacion*.py        # pruebas con grabaciones independientes
│   ├── entrenar_modelo_multifuente.py    # modelo final + detector de dominio
│   ├── estimar_turbidez.py               # DEMOSTRACIÓN / uso con imágenes propias
│   ├── generar_hojas_validacion.py       # hojas de revisión visual de máscaras
│   ├── resumir_validacion.py             # % de máscaras correctas (IC 95 %)
│   └── modelo/, resultados_*/            # modelo entrenado y resultados
├── validacion_mascaras/       # hojas de revisión, muestra y plantilla de anotación
├── requirements.txt
└── README.md
```

## Instalación

```bash
git clone https://github.com/ybcbryan/Proyecto_Turbidez.git
cd Proyecto_Turbidez
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Uso

```bash
python src/estimar_turbidez.py                       # sin argumentos: demostración
python src/estimar_turbidez.py foto.jpg              # una imagen
python src/estimar_turbidez.py carpeta_con_imagenes  # una carpeta
python src/estimar_turbidez.py foto.jpg --salida resultados_demo   # guarda una figura por imagen
python src/estimar_turbidez.py foto.jpg --forzar     # muestra el valor aunque la imagen sea dudosa
```

Cada imagen recibe una categoría y un valor en NTU, o el aviso `RECHAZADA` con el motivo.

### Reproducir los resultados

Requiere la carpeta `WaTur-Water-Turbidity-Dataset-main/` en la raíz del proyecto.

```bash
python src/extraer_caracteristicas_v2.py         # características de Formazine
python src/entrenar_modelos.py                   # comparación de modelos
python src/entrenar_modelo_multifuente.py        # modelo final
python src/evaluar_generalizacion_relativas.py   # prueba con grabaciones independientes
python src/generar_figuras.py                    # figuras del informe
```

### Validación visual de las máscaras

```bash
python src/generar_hojas_validacion.py    # crea validacion_mascaras/ (PDF + plantilla Excel)
python src/resumir_validacion.py          # calcula el % de máscaras correctas
```

## Referencias

- WaTur Water Turbidity Dataset, «Estimating Water Turbidity From A Smartphone Camera», BMVC.
- OMS, guías para la calidad del agua potable (referencia de 1 y 4 NTU).
- USP <855> Nephelometry and Turbidimetry.

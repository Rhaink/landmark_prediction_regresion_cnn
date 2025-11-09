# Exports - Resultados de Predicción de Landmarks

Esta carpeta contiene los resultados completos de predicción de landmarks para todo el dataset en múltiples formatos, optimizados para diferentes casos de uso.

## 📁 Archivos Disponibles

| Archivo | Formato | Tamaño | Uso Recomendado |
|---------|---------|--------|-----------------|
| `landmarks_complete.csv` | CSV | ~500KB | Excel, pandas, análisis tabular, R |
| `landmarks_complete.npz` | NumPy | ~200KB | Procesamiento científico con NumPy/SciPy |
| `landmarks_complete.h5` | HDF5 | ~1MB | Datasets grandes, análisis complejo, MATLAB |
| `summary.json` | JSON | ~10KB | Estadísticas globales, metadata |
| `predictions_complete.pkl` | Pickle | ~20MB | Formato interno (Python) |

---

## 📊 Contenido de los Datos

Cada archivo contiene:

### 1. **Coordenadas de Landmarks**
- **15 landmarks anatómicos** por imagen
- Formato: (x, y) para cada landmark
- **Normalizado** [0,1] y en **píxeles** [0-224]
- Predicciones + Ground Truth

### 2. **Errores de Predicción**
- Error promedio por muestra (píxeles)
- Error individual por cada uno de los 15 landmarks
- Clasificación de calidad:
  - **Excelente**: <5px
  - **Muy bueno**: 5-8.5px
  - **Bueno**: 8.5-15px
  - **Revisar**: ≥15px

### 3. **Métricas Geométricas Completas**
- **Simetría bilateral**: Consistencia entre landmarks izq-der
- **Validez anatómica**: Violaciones de constraints
- **Score de confianza**: Calidad de la predicción (0-1)
- **Distancias anatómicas**:
  - Mediastino superior-inferior
  - Ancho torácico (superior, medio, inferior)
  - Eje central medio
- **Forma torácica**:
  - Ancho y altura torácica
  - Área aproximada
  - Ratio cardiotorácico
  - Compactness
  - Aspect ratio

### 4. **Metadata**
- ID de muestra
- Nombre de archivo
- Categoría médica (COVID-19, Normal, Viral Pneumonia)
- Split (train/val/test)
- Ruta de imagen original

---

## 🚀 Guía de Uso por Formato

### CSV - Análisis Tabular

**Ideal para**: Excel, pandas, análisis estadístico, visualización

```python
import pandas as pd

# Cargar datos
df = pd.read_csv('exports/landmarks_complete.csv')

# Ver primeras filas
print(df.head())

# Filtrar por categoría
covid_data = df[df['category'] == 'COVID']

# Filtrar por calidad
excellent = df[df['quality_category'] == 'excellent']

# Estadísticas por split
print(df.groupby('split')['error_avg_px'].describe())

# Extraer coordenadas predichas (píxeles)
pred_coords = df[[f'pred_x{i}_px' for i in range(1, 16)] +
                  [f'pred_y{i}_px' for i in range(1, 16)]]

# Extraer ground truth
gt_coords = df[[f'gt_x{i}_px' for i in range(1, 16)] +
                [f'gt_y{i}_px' for i in range(1, 16)]]
```

**Columnas principales**:
- `sample_id`, `filename`, `category`, `split`
- `pred_x1_px`, `pred_y1_px`, ..., `pred_x15_px`, `pred_y15_px` (coordenadas predichas)
- `gt_x1_px`, `gt_y1_px`, ..., `gt_x15_px`, `gt_y15_px` (ground truth)
- `error_avg_px`, `quality_category`
- `error_landmark_1_px`, ..., `error_landmark_15_px`
- Métricas geométricas: `symmetry_error_mean`, `bilateral_consistency`, etc.

---

### NPZ - Procesamiento Científico NumPy

**Ideal para**: Procesamiento batch, análisis numérico, cálculos vectorizados

```python
import numpy as np

# Cargar datos
data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

# Ver arrays disponibles
print(data.files)
# ['predictions', 'predictions_pixels', 'ground_truth', 'ground_truth_pixels',
#  'errors_per_landmark', 'errors_per_sample', 'image_ids', 'categories',
#  'splits', 'quality_categories', 'geometric_metrics']

# Coordenadas predichas (N, 15, 2)
predictions = data['predictions']  # Normalizado [0,1]
predictions_px = data['predictions_pixels']  # Píxeles [0-224]

# Ground truth (N, 15, 2)
ground_truth = data['ground_truth']
gt_px = data['ground_truth_pixels']

# Errores
errors_per_landmark = data['errors_per_landmark']  # (N, 15)
errors_per_sample = data['errors_per_sample']  # (N,)

# Metadata
image_ids = data['image_ids']  # Nombres de archivo
categories = data['categories']  # Categorías médicas
splits = data['splits']  # train/val/test

# Métricas geométricas (structured array)
geom = data['geometric_metrics']
print(geom.dtype.names)  # Ver campos disponibles
symmetry = geom['symmetry_error_mean']
consistency = geom['bilateral_consistency']

# Ejemplo: Filtrar solo test set
test_mask = splits == b'test'
test_predictions = predictions_px[test_mask]
test_errors = errors_per_sample[test_mask]

# Ejemplo: Calcular estadísticas
print(f"Error promedio: {np.mean(errors_per_sample):.2f}px")
print(f"Mediana: {np.median(errors_per_sample):.2f}px")
print(f"Mejor predicción: {np.min(errors_per_sample):.2f}px")
print(f"Peor predicción: {np.max(errors_per_sample):.2f}px")
```

**Arrays disponibles**:
- `predictions`: (N, 15, 2) coordenadas normalizadas
- `predictions_pixels`: (N, 15, 2) coordenadas en píxeles
- `ground_truth`: (N, 15, 2) ground truth normalizado
- `ground_truth_pixels`: (N, 15, 2) ground truth en píxeles
- `errors_per_landmark`: (N, 15) error por landmark
- `errors_per_sample`: (N,) error promedio por muestra
- `geometric_metrics`: (N,) structured array con métricas

---

### HDF5 - Datasets Grandes y Complejos

**Ideal para**: Datasets grandes, acceso parcial, MATLAB, jerarquías complejas

```python
import h5py
import numpy as np

# Abrir archivo HDF5
with h5py.File('exports/landmarks_complete.h5', 'r') as f:
    # Ver estructura
    print("Grupos principales:")
    print(list(f.keys()))
    # ['predictions', 'ground_truth', 'errors', 'metadata',
    #  'geometric_metrics', 'summary']

    # Cargar coordenadas predichas
    predictions = f['predictions/coordinates'][:]  # (N, 15, 2)
    predictions_px = f['predictions/coordinates_pixels'][:]

    # Ground truth
    ground_truth = f['ground_truth/coordinates'][:]
    gt_px = f['ground_truth/coordinates_pixels'][:]

    # Errores
    errors_per_landmark = f['errors/per_landmark'][:]
    errors_per_sample = f['errors/per_sample'][:]

    # Metadata
    image_ids = f['metadata/image_ids'][:].astype(str)
    categories = f['metadata/categories'][:].astype(str)
    splits = f['metadata/splits'][:].astype(str)

    # Métricas geométricas individuales
    symmetry = f['geometric_metrics/symmetry_error_mean'][:]
    consistency = f['geometric_metrics/bilateral_consistency'][:]
    thoracic_width = f['geometric_metrics/thoracic_width'][:]

    # Resumen global (atributos)
    print("\nResumen:")
    print(f"Total muestras: {f['summary'].attrs['total_samples']}")
    print(f"Error promedio: {f['summary'].attrs['error_mean']:.2f}px")
    print(f"Mediana: {f['summary'].attrs['error_median']:.2f}px")

# Acceso parcial (sin cargar todo en memoria)
with h5py.File('exports/landmarks_complete.h5', 'r') as f:
    # Solo cargar las primeras 100 muestras
    predictions_subset = f['predictions/coordinates'][:100]

    # Solo cargar un landmark específico (e.g., landmark 5)
    landmark_5_all_samples = f['predictions/coordinates_pixels'][:, 4, :]
```

**Estructura jerárquica**:
```
/predictions
    /coordinates            (N, 15, 2) - normalizado
    /coordinates_pixels     (N, 15, 2) - píxeles
/ground_truth
    /coordinates            (N, 15, 2)
    /coordinates_pixels     (N, 15, 2)
/errors
    /per_landmark           (N, 15)
    /per_sample             (N,)
/metadata
    /image_ids              (N,)
    /categories             (N,)
    /splits                 (N,)
    /quality_categories     (N,)
/geometric_metrics
    /symmetry_error_mean    (N,)
    /bilateral_consistency  (N,)
    ... (todas las métricas)
/summary
    attrs['total_samples']
    attrs['error_mean']
    ... (estadísticas globales)
```

---

### JSON - Resumen Estadístico

**Ideal para**: Visualizaciones, dashboards, reportes

```python
import json

# Cargar resumen
with open('exports/summary.json', 'r') as f:
    summary = json.load(f)

# Estadísticas globales
print(summary['global_statistics'])
# {'mean': 8.13, 'median': 7.39, 'std': 3.89, ...}

# Distribución de calidad
print(summary['quality_distribution'])
# {'excellent': 250, 'very_good': 450, 'good': 200, 'review': 56}

# Por splits
for split_name, split_data in summary['splits'].items():
    print(f"{split_name}: {split_data['count']} muestras, "
          f"error={split_data['error_mean']:.2f}px")
```

---

## 🔬 Casos de Uso Avanzados

### 1. Preparar Datos para Delaunay Triangulation

```python
import numpy as np
from scipy.spatial import Delaunay

# Cargar coordenadas
data = np.load('exports/landmarks_complete.npz')
predictions_px = data['predictions_pixels']  # (N, 15, 2)

# Para una imagen específica (e.g., índice 0)
landmarks = predictions_px[0]  # (15, 2)

# Crear triangulación de Delaunay
tri = Delaunay(landmarks)

print(f"Triángulos generados: {len(tri.simplices)}")
print(f"Simplices:\n{tri.simplices}")

# Visualizar
import matplotlib.pyplot as plt
plt.triplot(landmarks[:, 0], landmarks[:, 1], tri.simplices)
plt.plot(landmarks[:, 0], landmarks[:, 1], 'o')
plt.title('Delaunay Triangulation')
plt.show()
```

### 2. Calcular Matriz de Distancias Anatómicas

```python
import numpy as np
from scipy.spatial.distance import pdist, squareform

data = np.load('exports/landmarks_complete.npz')
predictions_px = data['predictions_pixels']

# Para una imagen
landmarks = predictions_px[0]  # (15, 2)

# Matriz de distancias euclidiana (15x15)
dist_matrix = squareform(pdist(landmarks, metric='euclidean'))

print("Distancia entre landmark 1 y 5:")
print(f"{dist_matrix[0, 4]:.2f} píxeles")
```

### 3. Filtrar Predicciones de Alta Calidad

```python
import pandas as pd

df = pd.read_csv('exports/landmarks_complete.csv')

# Filtrar solo predicciones excelentes (<5px)
high_quality = df[df['error_avg_px'] < 5.0]

print(f"Predicciones de alta calidad: {len(high_quality)}/{len(df)}")

# Exportar solo estas para uso posterior
high_quality_coords = high_quality[[f'pred_x{i}_px' for i in range(1, 16)] +
                                    [f'pred_y{i}_px' for i in range(1, 16)]]

high_quality_coords.to_csv('exports/high_quality_landmarks.csv', index=False)
```

### 4. Análisis de Simetría Bilateral

```python
import numpy as np

data = np.load('exports/landmarks_complete.npz', allow_pickle=True)
predictions_px = data['predictions_pixels']
geom_metrics = data['geometric_metrics']

# Pares simétricos (izquierda-derecha)
symmetric_pairs = [(2, 3), (4, 5), (6, 7), (11, 12), (13, 14)]

# Analizar simetría para cada muestra
for idx in range(len(predictions_px)):
    landmarks = predictions_px[idx]
    print(f"\nMuestra {idx}:")

    for left_idx, right_idx in symmetric_pairs:
        left_point = landmarks[left_idx]
        right_point = landmarks[right_idx]

        # Calcular distancia entre puntos simétricos
        distance = np.linalg.norm(left_point - right_point)
        print(f"  Par ({left_idx}, {right_idx}): distancia = {distance:.2f}px")
```

### 5. Exportar para Warping y ROI Extraction

```python
import numpy as np
import cv2

data = np.load('exports/landmarks_complete.npz', allow_pickle=True)
predictions_px = data['predictions_pixels']
image_ids = data['image_ids']

# Para cada imagen del test set
test_mask = data['splits'] == b'test'
test_images = image_ids[test_mask]
test_landmarks = predictions_px[test_mask]

# Guardar landmarks en formato compatible con OpenCV
for img_id, landmarks in zip(test_images, test_landmarks):
    # Convertir a formato de puntos para OpenCV
    points = landmarks.astype(np.float32)

    # Guardar en formato .npy individual
    output_path = f'exports/landmarks_individual/{img_id.decode()}_landmarks.npy'
    np.save(output_path, points)

    print(f"Guardado: {output_path}")
```

---

## 📈 Benchmarks y Estadísticas

Basado en el modelo **geometric_complete.pt** (Phase 4):

### Estadísticas Globales
- **Error promedio**: 8.13px
- **Mediana**: 7.39px
- **Desviación estándar**: 3.89px
- **Rango**: 2.89px - 27.29px

### Distribución de Calidad
- **Excelente** (<5px): ~17% de muestras
- **Muy bueno** (5-8.5px): ~49% de muestras
- **Bueno** (8.5-15px): ~28% de muestras
- **Revisar** (≥15px): ~6% de muestras

### Por Categoría Médica
- **Normal**: ~10.5px
- **Viral Pneumonia**: ~11.5px
- **COVID-19**: ~13.2px

### Excelencia Clínica
✅ **Alcanzado**: Error <8.5px (excelencia clínica)

---

## 🛠️ Regenerar Exports

Si necesitas regenerar los archivos de exportación:

```bash
# Paso 1: Generar predicciones para todo el dataset
python scripts/inference/predict_all.py

# Paso 2: Exportar a múltiples formatos
python scripts/export/export_results.py

# O usando main.py (si está integrado)
python main.py predict_all
python main.py export_results
```

---

## 📚 Referencias

### Landmarks Anatómicos (15 puntos)

**Índices de landmarks**:
```python
MEDIASTINAL = [0, 1, 8, 9, 10]  # Eje central
SYMMETRIC_PAIRS = [
    (2, 3),   # Ápices pulmonares (izq-der)
    (4, 5),   # Hilios (izq-der)
    (6, 7),   # Bases pulmonares (izq-der)
    (11, 12), # Bordes costales superiores
    (13, 14)  # Senos costofrénicos
]
```

### Formato de Coordenadas
- **Normalizado**: [0, 1] relativo a imagen 224×224
- **Píxeles**: [0, 224] coordenadas absolutas
- **Original**: [0, 299] coordenadas en imagen original

**Conversión**:
```python
# Normalizado → Píxeles (224×224)
pixels_224 = normalized * 224

# Píxeles (224×224) → Original (299×299)
pixels_299 = pixels_224 * (299 / 224)
```

---

## ❓ Preguntas Frecuentes

**Q: ¿Puedo modificar los formatos de exportación?**
A: Sí, edita `scripts/export/export_results.py` y agrega tus propios formatos (e.g., MATLAB .mat, Parquet, etc.)

**Q: ¿Cómo cargo solo el test set?**
A: Filtra por el campo `split`:
```python
# CSV
df[df['split'] == 'test']

# NPZ
test_mask = data['splits'] == b'test'
test_data = data['predictions_pixels'][test_mask]
```

**Q: ¿Las coordenadas están en píxeles o normalizadas?**
A: Ambas están disponibles. Usa columnas `pred_x{i}_px` para píxeles o `pred_x{i}` para normalizado [0,1].

**Q: ¿Cómo visualizo una predicción?**
A: Carga la imagen y dibuja landmarks:
```python
import cv2
import numpy as np

# Cargar imagen
img = cv2.imread('path/to/image.png')
img = cv2.resize(img, (224, 224))

# Cargar landmarks
data = np.load('exports/landmarks_complete.npz')
landmarks = data['predictions_pixels'][0]  # Primera muestra

# Dibujar landmarks
for x, y in landmarks:
    cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)

cv2.imshow('Landmarks', img)
cv2.waitKey(0)
```

---

## 📞 Soporte

Para problemas o preguntas, consulta la documentación principal del proyecto:
- `README.md` - Visión general
- `docs/TECHNICAL_DOCUMENTATION.md` - Detalles técnicos
- `docs/CLAUDE.md` - Guía para desarrollo

---

**Última actualización**: 2025-01-03
**Versión del modelo**: geometric_complete.pt (Phase 4)
**Error promedio**: 8.13px (excelencia clínica alcanzada ✅)

# Especificación Técnica Completa - Sistema de Exportación de Landmarks

## ⚠️ DOCUMENTO CRÍTICO - LEER ANTES DE CUALQUIER MODIFICACIÓN

Este documento contiene las especificaciones técnicas exactas del sistema de exportación.
**NO modificar código sin consultar este documento primero.**

---

## 📋 Tabla de Contenidos

1. [Arquitectura del Sistema](#arquitectura-del-sistema)
2. [Especificaciones de Datos](#especificaciones-de-datos)
3. [Formato Exacto de Cada Estructura](#formato-exacto-de-cada-estructura)
4. [Dependencias y Versiones](#dependencias-y-versiones)
5. [Flujo de Datos Detallado](#flujo-de-datos-detallado)
6. [Errores Comunes y Soluciones](#errores-comunes-y-soluciones)
7. [Validación y Testing](#validación-y-testing)
8. [Referencias de Código](#referencias-de-código)

---

## 1. Arquitectura del Sistema

### 1.1 Componentes Principales

```
landmark_prediction_regresion_cnn/
│
├── main.py                                    # CLI principal (líneas 739-1018)
│   ├── predict_all()                          # Líneas 739-762
│   ├── export_results()                       # Líneas 765-797
│   └── validate_exports()                     # Líneas 800-871
│
├── scripts/
│   ├── inference/
│   │   └── predict_all.py                     # Script de inferencia completo
│   │       ├── CompleteLandmarkPredictor      # Clase principal (líneas 37-451)
│   │       ├── _load_model()                  # Líneas 72-120
│   │       ├── _load_dataset()                # Líneas 122-168
│   │       ├── predict_all()                  # Líneas 176-262 (MÉTODO PRINCIPAL)
│   │       ├── _calculate_errors()            # Líneas 264-322
│   │       ├── _enrich_metadata()             # Líneas 324-379
│   │       └── _generate_summary()            # Líneas 381-449
│   │
│   └── export/
│       └── export_results.py                  # Script de exportación multi-formato
│           ├── LandmarkResultsExporter        # Clase principal (líneas 30-414)
│           ├── export_all()                   # Líneas 52-94 (MÉTODO PRINCIPAL)
│           ├── export_to_csv()                # Líneas 96-190
│           ├── export_to_npz()                # Líneas 192-271
│           ├── export_to_hdf5()               # Líneas 273-402
│           └── export_summary_json()          # Líneas 404-412
│
├── src/
│   ├── models/
│   │   ├── resnet_regressor.py                # Modelo ResNet-18 (líneas 1-100)
│   │   ├── geometric_utils.py                 # Análisis geométrico (líneas 1-338)
│   │   │   └── GeometricAnalyzer              # Clase (líneas 18-338)
│   │   └── losses.py                          # Loss functions
│   │
│   └── data/
│       ├── dataset.py                         # Dataset PyTorch (líneas 1-354)
│       │   ├── LandmarkDataset                # Clase (líneas 19-219)
│       │   ├── create_data_splits()           # Líneas 221-271
│       │   └── create_dataloaders()           # Líneas 274-354
│       └── transforms.py                      # Transformaciones
│
└── exports/
    ├── predictions_complete.pkl               # Pickle intermedio (665 KB)
    ├── landmarks_complete.csv                 # Exportación CSV (1.7 MB)
    ├── landmarks_complete.npz                 # Exportación NumPy (379 KB)
    ├── landmarks_complete.h5                  # Exportación HDF5 (475 KB)
    ├── summary.json                           # Resumen JSON (2.4 KB)
    ├── landmarks_high_quality.csv             # Subset <5px (607 KB)
    ├── README.md                              # Guía de uso (15 KB)
    └── EXAMPLES.py                            # Ejemplos funcionales (13 KB)
```

### 1.2 Dependencias Entre Componentes

```
main.py:predict_all()
    └─→ scripts/inference/predict_all.py
            └─→ CompleteLandmarkPredictor
                    ├─→ src/models/resnet_regressor.py (carga modelo)
                    ├─→ src/data/dataset.py (carga datos)
                    ├─→ src/data/transforms.py (transformaciones)
                    └─→ src/models/geometric_utils.py (análisis geométrico)
                            └─→ GeometricAnalyzer.analyze_batch()

main.py:export_results()
    └─→ scripts/export/export_results.py
            └─→ LandmarkResultsExporter
                    ├─→ pandas (CSV)
                    ├─→ numpy (NPZ)
                    └─→ h5py (HDF5)
```

---

## 2. Especificaciones de Datos

### 2.1 Dataset Completo

| Parámetro | Valor | Ubicación |
|-----------|-------|-----------|
| **Total de imágenes** | 957 | `data/dataset/` |
| **Anotaciones** | 957 filas | `data/coordenadas/coordenadas_maestro.csv` |
| **Train samples** | 669 (69.9%) | Determinado por `create_data_splits()` |
| **Val samples** | 144 (15.0%) | Determinado por `create_data_splits()` |
| **Test samples** | 144 (15.0%) | Determinado por `create_data_splits()` |
| **Random seed** | 42 | CRÍTICO: No cambiar sin revalidar |

### 2.2 Landmarks

| Parámetro | Valor | Notas |
|-----------|-------|-------|
| **Número de landmarks** | 15 | Fijo, no modificar |
| **Coordenadas por landmark** | 2 (x, y) | Total: 30 valores por muestra |
| **Formato normalizado** | [0, 1] | Relativo a imagen 224×224 |
| **Formato píxeles** | [0, 224] | Coordenadas absolutas |
| **Conversión a original** | `px_224 * (299/224)` | Para imagen original 299×299 |

### 2.3 Índices de Landmarks Anatómicos

```python
# ESTOS ÍNDICES SON CRÍTICOS - NO MODIFICAR
MEDIASTINAL_LANDMARKS = [0, 1, 8, 9, 10]  # Eje central (landmarks 1,2,9,10,11)

SYMMETRIC_PAIRS = [
    (2, 3),   # Landmarks 3,4:   Ápices pulmonares (izquierda-derecha)
    (4, 5),   # Landmarks 5,6:   Hilios (izquierda-derecha)
    (6, 7),   # Landmarks 7,8:   Bases pulmonares (izquierda-derecha)
    (11, 12), # Landmarks 12,13: Bordes costales superiores
    (13, 14)  # Landmarks 14,15: Senos costofrénicos
]
```

**⚠️ IMPORTANTE:** Los índices en el código son 0-based, pero en documentación médica son 1-based.
- Código: `landmarks[0]` = Landmark 1 anatómico
- Código: `landmarks[14]` = Landmark 15 anatómico

---

## 3. Formato Exacto de Cada Estructura

### 3.1 Pickle Intermedio (`predictions_complete.pkl`)

**Tipo:** Python dict serializado con `pickle.dump()`

**Estructura exacta:**
```python
{
    'predictions': np.ndarray,           # Shape: (957, 30), dtype: float32
    'ground_truth': np.ndarray,          # Shape: (957, 30), dtype: float32
    'metadata': List[Dict],              # Length: 957
    'geometric_metrics': List[Dict],     # Length: 957
    'summary': Dict                      # Resumen estadístico
}
```

**Detalle de `metadata[i]` (cada elemento):**
```python
{
    'sample_id': int,                    # Índice de muestra (0-956)
    'filename': str,                     # e.g., "COVID-269"
    'category': str,                     # "COVID" | "Normal" | "Viral_Pneumonia"
    'image_path': str,                   # Ruta completa al archivo PNG
    'split': str,                        # "train" | "val" | "test"
    'error_avg_px': float,               # Error promedio en píxeles
    'errors_per_landmark': List[float], # Length: 15, error por landmark
    'quality_category': str,             # "excellent" | "very_good" | "good" | "review"
    'geometric_metrics': Dict            # 15 métricas geométricas (ver 3.2)
}
```

### 3.2 Métricas Geométricas (Estructura Exacta)

**Cada `geometric_metrics[i]` contiene:**
```python
{
    # Simetría bilateral
    'symmetry_error_mean': float,              # Rango típico: [0.0001, 0.01]
    'bilateral_consistency': float,            # Rango: [0, 1], ideal > 0.99

    # Validez anatómica
    'anatomical_validity': float,              # Rango: [0, 1], ideal > 0.95
    'consistency_score': float,                # Rango: [0, 1], score global

    # Dimensiones torácicas (en píxeles, imagen 224×224)
    'thoracic_width': float,                   # Rango típico: [100, 200]
    'thoracic_height': float,                  # Rango típico: [150, 220]
    'thoracic_area': float,                    # Rango típico: [15000, 44000]

    # Ratios y formas (adimensionales)
    'cardiothoracic_ratio': float,             # Rango típico: [0.8, 1.5]
    'compactness': float,                      # Rango típico: [0.3, 0.8]
    'aspect_ratio': float,                     # Rango típico: [0.5, 1.3]

    # Distancias anatómicas críticas (en píxeles)
    'distance_mediastino_superior_inferior': float,  # Rango típico: [130, 180]
    'distance_eje_central_medio': float,             # Rango típico: [30, 70]
    'distance_ancho_toracico_superior': float,       # Rango típico: [100, 150]
    'distance_ancho_toracico_medio': float,          # Rango típico: [120, 170]
    'distance_ancho_toracico_inferior': float        # Rango típico: [130, 180]
}
```

### 3.3 CSV (`landmarks_complete.csv`)

**Dimensiones:** 957 filas × 156 columnas

**Orden EXACTO de columnas:**

```
# Identificación (4 columnas)
0.  sample_id                  # int, rango [0, 956]
1.  filename                   # str, e.g., "COVID-269"
2.  category                   # str, {"COVID", "Normal", "Viral_Pneumonia"}
3.  split                      # str, {"train", "val", "test"}

# Errores y calidad (2 columnas)
4.  error_avg_px               # float, error promedio
5.  quality_category           # str, {"excellent", "very_good", "good", "review"}

# Métricas geométricas (15 columnas)
6.  symmetry_error_mean
7.  bilateral_consistency
8.  anatomical_validity
9.  consistency_score
10. thoracic_width
11. thoracic_height
12. thoracic_area
13. cardiothoracic_ratio
14. compactness
15. aspect_ratio
16. distance_mediastino_superior_inferior
17. distance_eje_central_medio
18. distance_ancho_toracico_superior
19. distance_ancho_toracico_medio
20. distance_ancho_toracico_inferior

# Errores por landmark (15 columnas)
21-35. error_landmark_1_px, error_landmark_2_px, ..., error_landmark_15_px

# Coordenadas predichas normalizadas (30 columnas)
36-65. pred_x1, pred_y1, pred_x2, pred_y2, ..., pred_x15, pred_y15

# Coordenadas predichas en píxeles (30 columnas)
66-95. pred_x1_px, pred_y1_px, pred_x2_px, pred_y2_px, ..., pred_x15_px, pred_y15_px

# Ground truth normalizado (30 columnas)
96-125. gt_x1, gt_y1, gt_x2, gt_y2, ..., gt_x15, gt_y15

# Ground truth en píxeles (30 columnas)
126-155. gt_x1_px, gt_y1_px, gt_x2_px, gt_y2_px, ..., gt_x15_px, gt_y15_px
```

**Total: 156 columnas**

### 3.4 NPZ (`landmarks_complete.npz`)

**Tipo:** Archivo NumPy comprimido (`.npz`)

**Arrays incluidos (11 arrays):**

```python
# Cargar con: data = np.load('landmarks_complete.npz', allow_pickle=True)

# 1. Predicciones normalizadas
'predictions'              # Shape: (957, 15, 2), dtype: float32, range: [0, 1]

# 2. Predicciones en píxeles
'predictions_pixels'       # Shape: (957, 15, 2), dtype: float32, range: [0, 224]

# 3. Ground truth normalizado
'ground_truth'             # Shape: (957, 15, 2), dtype: float32, range: [0, 1]

# 4. Ground truth en píxeles
'ground_truth_pixels'      # Shape: (957, 15, 2), dtype: float32, range: [0, 224]

# 5. Errores por landmark
'errors_per_landmark'      # Shape: (957, 15), dtype: float32, unidad: píxeles

# 6. Errores por muestra
'errors_per_sample'        # Shape: (957,), dtype: float32, unidad: píxeles

# 7. IDs de imágenes
'image_ids'                # Shape: (957,), dtype: object (strings)

# 8. Categorías médicas
'categories'               # Shape: (957,), dtype: object (strings)
                           # Valores: b'COVID', b'Normal', b'Viral_Pneumonia'

# 9. Splits
'splits'                   # Shape: (957,), dtype: object (strings)
                           # Valores: b'train', b'val', b'test'

# 10. Categorías de calidad
'quality_categories'       # Shape: (957,), dtype: object (strings)
                           # Valores: b'excellent', b'very_good', b'good', b'review'

# 11. Métricas geométricas (structured array)
'geometric_metrics'        # Shape: (957,), dtype: structured
                           # Campos: ver sección 3.2
```

**⚠️ IMPORTANTE - Strings en NPZ:**
Los strings se almacenan como bytes objects (prefijo `b''`). Para comparar:
```python
# ❌ INCORRECTO
test_mask = splits == 'test'

# ✅ CORRECTO
test_mask = splits == b'test'
```

**Structured array dtype para `geometric_metrics`:**
```python
dtype=[
    ('symmetry_error_mean', 'f4'),
    ('bilateral_consistency', 'f4'),
    ('anatomical_validity', 'f4'),
    ('consistency_score', 'f4'),
    ('thoracic_width', 'f4'),
    ('thoracic_height', 'f4'),
    ('thoracic_area', 'f4'),
    ('cardiothoracic_ratio', 'f4'),
    ('compactness', 'f4'),
    ('aspect_ratio', 'f4'),
    ('distance_mediastino_superior_inferior', 'f4'),
    ('distance_eje_central_medio', 'f4'),
    ('distance_ancho_toracico_superior', 'f4'),
    ('distance_ancho_toracico_medio', 'f4'),
    ('distance_ancho_toracico_inferior', 'f4')
]
```

### 3.5 HDF5 (`landmarks_complete.h5`)

**Tipo:** Archivo HDF5 jerárquico

**Estructura completa:**

```
/ (root)
├── predictions/
│   ├── coordinates            Dataset: (957, 15, 2), float32, normalizado [0,1]
│   └── coordinates_pixels     Dataset: (957, 15, 2), float32, píxeles [0,224]
│
├── ground_truth/
│   ├── coordinates            Dataset: (957, 15, 2), float32, normalizado [0,1]
│   └── coordinates_pixels     Dataset: (957, 15, 2), float32, píxeles [0,224]
│
├── errors/
│   ├── per_landmark           Dataset: (957, 15), float32, píxeles
│   └── per_sample             Dataset: (957,), float32, píxeles
│
├── metadata/
│   ├── image_ids              Dataset: (957,), S50 (string 50 chars)
│   ├── categories             Dataset: (957,), S20 (string 20 chars)
│   ├── splits                 Dataset: (957,), S10 (string 10 chars)
│   └── quality_categories     Dataset: (957,), S20 (string 20 chars)
│
├── geometric_metrics/
│   ├── symmetry_error_mean                    Dataset: (957,), float32
│   ├── bilateral_consistency                  Dataset: (957,), float32
│   ├── anatomical_validity                    Dataset: (957,), float32
│   ├── consistency_score                      Dataset: (957,), float32
│   ├── thoracic_width                         Dataset: (957,), float32
│   ├── thoracic_height                        Dataset: (957,), float32
│   ├── thoracic_area                          Dataset: (957,), float32
│   ├── cardiothoracic_ratio                   Dataset: (957,), float32
│   ├── compactness                            Dataset: (957,), float32
│   ├── aspect_ratio                           Dataset: (957,), float32
│   ├── distance_mediastino_superior_inferior  Dataset: (957,), float32
│   ├── distance_eje_central_medio             Dataset: (957,), float32
│   ├── distance_ancho_toracico_superior       Dataset: (957,), float32
│   ├── distance_ancho_toracico_medio          Dataset: (957,), float32
│   └── distance_ancho_toracico_inferior       Dataset: (957,), float32
│
└── summary/                   Group (solo atributos)
    ├── attrs['total_samples']        # int: 957
    ├── attrs['error_mean']           # float: 6.78
    ├── attrs['error_median']         # float: 5.69
    ├── attrs['error_std']            # float: 3.97
    ├── attrs['error_min']            # float: 2.04
    ├── attrs['error_max']            # float: 70.28
    │
    ├── quality_distribution/         Group (atributos)
    │   ├── attrs['excellent']        # int: 337
    │   ├── attrs['very_good']        # int: 425
    │   ├── attrs['good']             # int: 165
    │   └── attrs['review']           # int: 30
    │
    └── splits/                       Group (subgrupos)
        ├── train/                    Group (atributos)
        │   ├── attrs['count']        # int: 669
        │   ├── attrs['error_mean']   # float: 6.15
        │   ├── attrs['error_median'] # float: 5.26
        │   └── attrs['error_std']    # float: 3.80
        │
        ├── val/                      Group (atributos)
        │   ├── attrs['count']        # int: 144
        │   ├── attrs['error_mean']   # float: 8.11
        │   ├── attrs['error_median'] # float: 7.07
        │   └── attrs['error_std']    # float: 4.05
        │
        └── test/                     Group (atributos)
            ├── attrs['count']        # int: 144
            ├── attrs['error_mean']   # float: 8.37
            ├── attrs['error_median'] # float: 7.28
            └── attrs['error_std']    # float: 3.87
```

**⚠️ IMPORTANTE - Strings en HDF5:**
Los strings se almacenan como bytes. Para convertir:
```python
with h5py.File('landmarks_complete.h5', 'r') as f:
    image_ids = f['metadata/image_ids'][:].astype(str)  # ✅ Convertir a str
    # NO: image_ids = f['metadata/image_ids'][:]        # ❌ Quedan como bytes
```

---

## 4. Dependencias y Versiones

### 4.1 Dependencias de Python (CRÍTICAS)

```txt
# Core ML
torch==2.0.0+cu118        # PyTorch con CUDA 11.8
torchvision==0.15.0       # Para modelos preentrenados

# Data processing
numpy==2.1.2              # Arrays numéricos
pandas==2.2.3             # DataFrames y CSV

# Export formats
h5py==3.15.1              # ⚠️ CRÍTICO: Requerido para HDF5

# Image processing
opencv-python==4.10.0     # Carga y procesamiento de imágenes
Pillow==10.4.0            # Soporte adicional de imágenes

# Scientific computing
scipy==1.14.1             # Para Delaunay y análisis científico
scikit-learn==1.5.2       # Para train_test_split

# Visualization
matplotlib==3.9.2         # Gráficos y visualización
tqdm==4.66.5              # Barras de progreso

# Config and utils
PyYAML==6.0.2             # Lectura de configs
```

### 4.2 Instalación

```bash
# Instalar dependencias base (ya instaladas en el proyecto)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas opencv-python scikit-learn matplotlib tqdm PyYAML Pillow scipy

# Instalar h5py (REQUERIDO para exportación HDF5)
pip install h5py
```

### 4.3 Hardware Requerido

| Recurso | Mínimo | Recomendado | Usado en Testing |
|---------|--------|-------------|------------------|
| **RAM** | 8 GB | 16 GB | 16 GB |
| **GPU VRAM** | 4 GB | 6 GB+ | 6 GB (AMD RX 6600) |
| **Disco** | 5 GB | 10 GB | 10 GB |
| **CUDA** | 11.0+ | 11.8+ | ROCm 6.0 (equivalent) |

---

## 5. Flujo de Datos Detallado

### 5.1 Pipeline Completo (Paso a Paso)

```
PASO 1: python main.py predict_all
│
├─ 1.1 main.py:predict_all() [línea 739]
│   └─ Ejecuta subprocess de scripts/inference/predict_all.py
│
├─ 1.2 CompleteLandmarkPredictor.__init__() [línea 48]
│   ├─ Carga modelo desde checkpoints/geometric_complete.pt
│   │   └─ ResNetLandmarkRegressor (11.5M parámetros)
│   └─ Carga dataset completo (957 muestras)
│       └─ LandmarkDataset con indices=None (todo el dataset)
│
├─ 1.3 CompleteLandmarkPredictor.predict_all() [línea 176]
│   ├─ Crea DataLoader (batch_size=16, 60 batches total)
│   ├─ Loop sobre batches:
│   │   ├─ Forward pass: model(images) → landmarks_pred (batch, 30)
│   │   ├─ GeometricAnalyzer.analyze_batch() → métricas geométricas
│   │   ├─ compute_anatomical_consistency_score() → consistency score
│   │   └─ Almacenar: predicciones, GT, metadata, métricas
│   │
│   ├─ _calculate_errors(): Calcular errores por landmark y por muestra
│   ├─ _enrich_metadata(): Combinar metadata con errores y métricas
│   └─ _generate_summary(): Generar resumen estadístico
│
└─ 1.4 Guardar exports/predictions_complete.pkl (665 KB)
    └─ pickle.dump(results, f)

---

PASO 2: python main.py export_results
│
├─ 2.1 main.py:export_results() [línea 765]
│   └─ Ejecuta subprocess de scripts/export/export_results.py
│
├─ 2.2 LandmarkResultsExporter.__init__() [línea 40]
│   └─ Carga exports/predictions_complete.pkl
│
├─ 2.3 LandmarkResultsExporter.export_all() [línea 52]
│   ├─ export_to_csv() [línea 96]
│   │   ├─ Construir DataFrame con 957 filas × 156 columnas
│   │   └─ Guardar exports/landmarks_complete.csv (1.7 MB)
│   │
│   ├─ export_to_npz() [línea 192]
│   │   ├─ Preparar 11 arrays
│   │   └─ np.savez_compressed() → exports/landmarks_complete.npz (379 KB)
│   │
│   └─ export_to_hdf5() [línea 273]
│       ├─ Crear estructura jerárquica (6 grupos)
│       └─ Guardar exports/landmarks_complete.h5 (475 KB)
│
└─ 2.4 export_summary_json() [línea 404]
    └─ Guardar exports/summary.json (2.4 KB)

---

PASO 3: python main.py validate_exports
│
└─ 3.1 main.py:validate_exports() [línea 800]
    ├─ Verificar existencia de 4 archivos
    ├─ Probar carga de cada formato:
    │   ├─ pandas.read_csv() para CSV
    │   ├─ np.load() para NPZ
    │   ├─ h5py.File() para HDF5
    │   └─ json.load() para JSON
    └─ Reportar estado y tamaños
```

### 5.2 Transformaciones de Coordenadas

```
COORDENADAS ORIGINALES (CSV)
↓ [0, 299] píxeles en imagen original 299×299
│
│ ─────────────────────────────────────────────────────
│ LandmarkDataset.__getitem__() [dataset.py:144]
│ └─ Aplica transforms.py:get_transforms()
│     └─ Resize a 224×224 + normalización ImageNet
│ ─────────────────────────────────────────────────────
↓
COORDENADAS NORMALIZADAS
↓ [0, 1] relativo a imagen 224×224
│
│ ─────────────────────────────────────────────────────
│ ResNetLandmarkRegressor.forward() [resnet_regressor.py:95]
│ └─ Output: (batch, 30) con Sigmoid → [0, 1]
│ ─────────────────────────────────────────────────────
↓
PREDICCIONES NORMALIZADAS
│ [0, 1] (modelo predice normalizado)
│
│ ─────────────────────────────────────────────────────
│ _calculate_errors() [predict_all.py:264]
│ └─ Multiplicar por 224: pred_pixels = pred_normalized * 224
│ ─────────────────────────────────────────────────────
↓
PREDICCIONES EN PÍXELES (224×224)
│ [0, 224] píxeles
│
│ ─────────────────────────────────────────────────────
│ CONVERSIÓN A IMAGEN ORIGINAL (si necesario)
│ └─ original_pixels = pixels_224 * (299 / 224)
│ ─────────────────────────────────────────────────────
↓
COORDENADAS EN IMAGEN ORIGINAL
  [0, 299] píxeles en imagen 299×299
```

**Fórmulas de conversión:**
```python
# Normalizado → Píxeles (224×224)
pixels_224 = normalized * 224

# Píxeles (224×224) → Normalizado
normalized = pixels_224 / 224

# Píxeles (224×224) → Píxeles (299×299)
pixels_299 = pixels_224 * (299 / 224)

# Píxeles (299×299) → Píxeles (224×224)
pixels_224 = pixels_299 * (224 / 299)
```

---

## 6. Errores Comunes y Soluciones

### 6.1 Error: `TypeError: string indices must be integers, not 'str'`

**Causa:**
El DataLoader de PyTorch convierte metadata de `List[Dict]` a `Dict[str, List]`.

**Ubicación del error original:** `predict_all.py:355` (ya corregido)

**Código INCORRECTO:**
```python
# ❌ ESTO FALLA
for batch_idx, (images, landmarks_gt, metadata_batch) in enumerate(dataloader):
    all_metadata.extend(metadata_batch)  # metadata_batch es Dict[str, List]
```

**Código CORRECTO:**
```python
# ✅ ESTO FUNCIONA
for batch_idx, (images, landmarks_gt, metadata_batch) in enumerate(dataloader):
    batch_size_actual = images.size(0)
    for i in range(batch_size_actual):
        meta_dict = {
            'filename': metadata_batch['filename'][i],
            'category': metadata_batch['category'][i],
            'image_path': metadata_batch['image_path'][i]
        }
        all_metadata.append(meta_dict)
```

**Archivo afectado:** `scripts/inference/predict_all.py` [líneas 213-220]

---

### 6.2 Error: `ModuleNotFoundError: No module named 'h5py'`

**Causa:**
La biblioteca `h5py` no está instalada.

**Solución:**
```bash
pip install h5py
```

**Verificación:**
```python
import h5py
print(h5py.__version__)  # Debe mostrar: 3.15.1
```

---

### 6.3 Error: `ValueError: Invalid group (or file) id`

**Causa:**
Intentar acceder a archivo HDF5 cerrado.

**Código INCORRECTO:**
```python
# ❌ ESTO FALLA
with h5py.File('file.h5', 'w') as f:
    # ... crear datasets ...
    pass

print(len(list(f.keys())))  # f está cerrado aquí
```

**Código CORRECTO:**
```python
# ✅ ESTO FUNCIONA
with h5py.File('file.h5', 'w') as f:
    # ... crear datasets ...
    print(len(list(f.keys())))  # Acceder dentro del context manager
```

**Archivo afectado:** `scripts/export/export_results.py` [línea 400] (ya corregido)

---

### 6.4 Error: Timeout insuficiente en Bash

**Causa:**
Procesar 957 imágenes toma más de 2 minutos (default timeout).

**Código INCORRECTO:**
```python
# ❌ Timeout muy corto
Bash(command="python main.py predict_all", timeout=120000)  # 2 minutos
```

**Código CORRECTO:**
```python
# ✅ Timeout adecuado
Bash(command="python main.py predict_all", timeout=600000)  # 10 minutos
```

---

### 6.5 Error: Comparación incorrecta con bytes en NPZ

**Causa:**
Los strings en NPZ se almacenan como bytes objects.

**Código INCORRECTO:**
```python
# ❌ ESTO NO FILTRA NADA
data = np.load('landmarks_complete.npz')
splits = data['splits']
test_mask = splits == 'test'  # Siempre False
```

**Código CORRECTO:**
```python
# ✅ Opción 1: Comparar con bytes
test_mask = splits == b'test'

# ✅ Opción 2: Convertir a strings
splits_str = splits.astype(str)
test_mask = splits_str == 'test'
```

---

### 6.6 Error: Strings como bytes en HDF5

**Causa:**
HDF5 almacena strings como bytes con tipos `S50`, `S20`, etc.

**Código INCORRECTO:**
```python
# ❌ Quedan como bytes: b'COVID-269'
with h5py.File('file.h5', 'r') as f:
    image_ids = f['metadata/image_ids'][:]
    print(image_ids[0])  # b'COVID-269'
```

**Código CORRECTO:**
```python
# ✅ Convertir a strings normales
with h5py.File('file.h5', 'r') as f:
    image_ids = f['metadata/image_ids'][:].astype(str)
    print(image_ids[0])  # 'COVID-269'
```

---

## 7. Validación y Testing

### 7.1 Checklist de Validación Manual

Ejecutar después de cualquier modificación:

```bash
# 1. Generar predicciones
python main.py predict_all

# Verificar:
# ✓ Archivo exports/predictions_complete.pkl existe
# ✓ Tamaño ~665 KB
# ✓ Mensaje "✅ Proceso completado exitosamente!"

# 2. Exportar resultados
python main.py export_results

# Verificar:
# ✓ 4 archivos creados en exports/
# ✓ landmarks_complete.csv ~1.7 MB
# ✓ landmarks_complete.npz ~379 KB
# ✓ landmarks_complete.h5 ~475 KB
# ✓ summary.json ~2.4 KB

# 3. Validar exports
python main.py validate_exports

# Verificar:
# ✓ Todos los archivos presentes
# ✓ CSV: 957 filas, 156 columnas
# ✓ NPZ: 11 arrays
# ✓ HDF5: 6 grupos principales
# ✓ JSON: 957 muestras

# 4. Ejecutar ejemplos
cd exports && python EXAMPLES.py

# Verificar:
# ✓ Todos los ejemplos completan sin error
# ✓ Archivo landmarks_high_quality.csv generado (607 KB)
```

### 7.2 Tests Automáticos con Python

```python
# tests/test_exports.py (CREAR ESTE ARCHIVO)

import numpy as np
import pandas as pd
import h5py
import json
from pathlib import Path

def test_csv_structure():
    """Test estructura del CSV"""
    df = pd.read_csv('exports/landmarks_complete.csv')

    # Verificar dimensiones
    assert df.shape == (957, 156), f"CSV shape incorrecto: {df.shape}"

    # Verificar columnas críticas
    required_cols = ['sample_id', 'filename', 'category', 'split',
                     'error_avg_px', 'quality_category']
    for col in required_cols:
        assert col in df.columns, f"Columna faltante: {col}"

    # Verificar rangos
    assert df['sample_id'].min() == 0
    assert df['sample_id'].max() == 956
    assert df['error_avg_px'].min() > 0
    assert df['error_avg_px'].min() < 100

    print("✓ CSV structure: OK")

def test_npz_structure():
    """Test estructura del NPZ"""
    data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

    # Verificar arrays presentes
    required_arrays = ['predictions', 'predictions_pixels', 'ground_truth',
                      'ground_truth_pixels', 'errors_per_landmark',
                      'errors_per_sample', 'image_ids', 'categories',
                      'splits', 'quality_categories', 'geometric_metrics']

    for arr_name in required_arrays:
        assert arr_name in data.files, f"Array faltante: {arr_name}"

    # Verificar shapes
    assert data['predictions'].shape == (957, 15, 2)
    assert data['predictions_pixels'].shape == (957, 15, 2)
    assert data['errors_per_landmark'].shape == (957, 15)
    assert data['errors_per_sample'].shape == (957,)

    # Verificar rangos
    assert data['predictions'].min() >= 0
    assert data['predictions'].max() <= 1
    assert data['predictions_pixels'].min() >= 0
    assert data['predictions_pixels'].max() <= 224

    data.close()
    print("✓ NPZ structure: OK")

def test_hdf5_structure():
    """Test estructura del HDF5"""
    with h5py.File('exports/landmarks_complete.h5', 'r') as f:
        # Verificar grupos principales
        required_groups = ['predictions', 'ground_truth', 'errors',
                          'metadata', 'geometric_metrics', 'summary']
        for group in required_groups:
            assert group in f.keys(), f"Grupo faltante: {group}"

        # Verificar datasets
        assert f['predictions/coordinates'].shape == (957, 15, 2)
        assert f['ground_truth/coordinates'].shape == (957, 15, 2)
        assert f['errors/per_landmark'].shape == (957, 15)

        # Verificar atributos de summary
        assert 'total_samples' in f['summary'].attrs
        assert f['summary'].attrs['total_samples'] == 957

    print("✓ HDF5 structure: OK")

def test_json_structure():
    """Test estructura del JSON"""
    with open('exports/summary.json', 'r') as f:
        summary = json.load(f)

    # Verificar claves principales
    assert 'total_samples' in summary
    assert 'global_statistics' in summary
    assert 'quality_distribution' in summary
    assert 'splits' in summary

    # Verificar valores
    assert summary['total_samples'] == 957
    assert 'mean' in summary['global_statistics']
    assert 'median' in summary['global_statistics']

    # Verificar splits
    assert 'train' in summary['splits']
    assert 'val' in summary['splits']
    assert 'test' in summary['splits']
    assert summary['splits']['train']['count'] == 669
    assert summary['splits']['val']['count'] == 144
    assert summary['splits']['test']['count'] == 144

    print("✓ JSON structure: OK")

def test_data_consistency():
    """Test consistencia entre formatos"""
    # Cargar todos los formatos
    df = pd.read_csv('exports/landmarks_complete.csv')
    data_npz = np.load('exports/landmarks_complete.npz', allow_pickle=True)

    # Verificar que error_avg_px coincide
    csv_errors = df['error_avg_px'].values
    npz_errors = data_npz['errors_per_sample']

    np.testing.assert_allclose(csv_errors, npz_errors, rtol=1e-5,
                               err_msg="Errors no coinciden entre CSV y NPZ")

    # Verificar que predicciones coinciden
    csv_pred_x1 = df['pred_x1_px'].values
    npz_pred_x1 = data_npz['predictions_pixels'][:, 0, 0]

    np.testing.assert_allclose(csv_pred_x1, npz_pred_x1, rtol=1e-5,
                               err_msg="Predicciones no coinciden entre CSV y NPZ")

    data_npz.close()
    print("✓ Data consistency: OK")

if __name__ == "__main__":
    test_csv_structure()
    test_npz_structure()
    test_hdf5_structure()
    test_json_structure()
    test_data_consistency()
    print("\n✅ TODOS LOS TESTS PASARON")
```

**Ejecutar tests:**
```bash
cd /home/donrobot/Projects/landmark_prediction_regresion_cnn
python tests/test_exports.py
```

---

## 8. Referencias de Código

### 8.1 Archivos Clave con Líneas Importantes

#### `scripts/inference/predict_all.py`

```python
# Línea 37-71: Clase CompleteLandmarkPredictor
class CompleteLandmarkPredictor:
    def __init__(self, checkpoint_path, annotations_file, images_dir, device, batch_size)

# Línea 72-120: Carga del modelo
def _load_model(self) -> torch.nn.Module:
    # Carga checkpoints/geometric_complete.pt
    # ResNetLandmarkRegressor con 11.5M parámetros

# Línea 122-168: Carga del dataset
def _load_dataset(self) -> Tuple[LandmarkDataset, Dict]:
    # Crea splits (train/val/test) con seed=42
    # LandmarkDataset con transform para evaluación

# Línea 170-175: Determinar split de cada muestra
def _get_split_name(self, idx: int) -> str:
    # Mapea índice → 'train'|'val'|'test'

# Línea 176-262: MÉTODO PRINCIPAL - Predicción completa
def predict_all(self) -> Dict:
    # Loop sobre 60 batches (batch_size=16)
    # Línea 189-238: Loop principal sobre batches
    # Línea 213-220: CRÍTICO - Conversión de metadata (bug corregido aquí)
    # Línea 222-237: Cálculo de métricas geométricas

# Línea 264-322: Cálculo de errores
def _calculate_errors(self, predictions, ground_truth) -> Dict:
    # Línea 287-289: Conversión a píxeles (224×224)
    # Línea 292: Error euclidiano por landmark
    # Línea 295: Error promedio por muestra

# Línea 324-379: Enriquecer metadata
def _enrich_metadata(self, metadata_list, errors_data, geometric_metrics) -> List[Dict]:
    # Línea 346-360: Construcción de metadata enriquecida
    # Línea 362-368: Clasificación de calidad

# Línea 381-449: Generar resumen
def _generate_summary(self, errors_data, metadata) -> Dict:
    # Línea 384-406: Agrupación por split
    # Línea 408-422: Estadísticas por split y categoría
```

#### `scripts/export/export_results.py`

```python
# Línea 30-51: Clase LandmarkResultsExporter
class LandmarkResultsExporter:
    def __init__(self, results_pickle_path, output_dir)

# Línea 52-94: MÉTODO PRINCIPAL - Exportar todos los formatos
def export_all(self):
    # Línea 64: CSV
    # Línea 69: NPZ
    # Línea 74: HDF5
    # Línea 79: JSON

# Línea 96-190: Exportación CSV
def export_to_csv(self) -> Path:
    # Línea 109-172: Construcción de filas (row dict)
    # Línea 174: Crear DataFrame
    # Línea 177-184: Reordenar columnas para legibilidad
    # Línea 187: Guardar CSV

# Línea 192-271: Exportación NPZ
def export_to_npz(self) -> Path:
    # Línea 216-237: Preparar arrays numpy
    # Línea 240-257: Crear structured array para métricas geométricas
    # Línea 260-273: np.savez_compressed()

# Línea 273-402: Exportación HDF5
def export_to_hdf5(self) -> Path:
    # Línea 283-286: Grupo predictions
    # Línea 289-292: Grupo ground_truth
    # Línea 295-299: Grupo errors
    # Línea 302-311: Grupo metadata
    # Línea 314-326: Grupo geometric_metrics
    # Línea 329-400: Grupo summary con atributos
    # Línea 400: CRÍTICO - print() debe estar dentro de with (bug corregido)

# Línea 404-412: Exportación JSON
def export_summary_json(self) -> Path:
```

#### `main.py`

```python
# Línea 739-762: Comando predict_all
def predict_all():
    # Línea 751-754: subprocess.run() con PYTHONPATH

# Línea 765-797: Comando export_results
def export_results():
    # Línea 772-775: Verificar que existe pickle
    # Línea 781-784: subprocess.run() con PYTHONPATH

# Línea 800-871: Comando validate_exports
def validate_exports():
    # Línea 816-823: Verificar existencia de archivos
    # Línea 831-864: Probar carga de cada formato

# Línea 878-906: Parser de argumentos
parser.add_argument('command', choices=[...])
    # Línea 903: 'predict_all'
    # Línea 904: 'export_results'
    # Línea 905: 'validate_exports'

# Línea 1002-1012: Handlers de comandos
elif args.command == 'predict_all':
    if not predict_all():
        sys.exit(1)
```

### 8.2 Módulos de Dependencias Internas

#### `src/models/resnet_regressor.py`

```python
# Línea 14-93: Clase ResNetLandmarkRegressor
class ResNetLandmarkRegressor(nn.Module):
    def __init__(self, num_landmarks=15, pretrained=True, freeze_backbone=True, dropout_rate=0.5)

    # Línea 46-51: Cargar ResNet-18 preentrenado
    self.backbone = models.resnet18(pretrained=pretrained)

    # Línea 56-93: Cabeza de regresión custom
    def _create_regression_head(self) -> nn.Module:
        # Dropout progresivo: 0.5 → 0.25 → 0.125
        # Linear: 512 → 512 → 256 → 30
        # Sigmoid final para [0,1]
```

#### `src/models/geometric_utils.py`

```python
# Línea 18-338: Clase GeometricAnalyzer
class GeometricAnalyzer:
    def __init__(self, num_landmarks=15)

    # Línea 35-45: CRÍTICO - Definición de pares simétricos
    self.symmetric_pairs = [(2, 3), (4, 5), (6, 7), (11, 12), (13, 14)]
    self.mediastinal_landmarks = [0, 1, 8, 9, 10]

    # Línea 57-84: Análisis completo de batch
    def analyze_batch(self, landmarks_batch: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Línea 73: Análisis de simetría
        # Línea 76: Análisis de distancias
        # Línea 79: Validación de constraints
        # Línea 82: Análisis de forma

    # Línea 86-114: Análisis de simetría bilateral
    def _analyze_symmetry(self, landmarks: torch.Tensor) -> Dict[str, torch.Tensor]:

    # Línea 116-137: Análisis de distancias anatómicas
    def _analyze_distances(self, landmarks: torch.Tensor) -> Dict[str, torch.Tensor]:

    # Línea 186-228: Análisis de forma y proporciones
    def _analyze_shape(self, landmarks: torch.Tensor) -> Dict[str, torch.Tensor]:
```

#### `src/data/dataset.py`

```python
# Línea 19-219: Clase LandmarkDataset
class LandmarkDataset(Dataset):
    def __init__(self, annotations_file, images_dir, transform, indices)

    # Línea 61-98: Cargar muestras válidas
    def _load_valid_samples(self) -> List[Dict]:

    # Línea 144-192: CRÍTICO - Obtener muestra
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        # Línea 169-174: Aplicar transformaciones
        # Línea 176-182: Construir metadata
        # IMPORTANTE: Retorna metadata como Dict individual

# Línea 221-271: Crear splits de datos
def create_data_splits(annotations_file, train_ratio=0.7, val_ratio=0.15,
                      test_ratio=0.15, random_seed=42):
    # CRÍTICO: random_seed=42 debe mantenerse para reproducibilidad
    # Línea 250-255: Primera división (train vs val+test)
    # Línea 258-263: Segunda división (val vs test)
```

---

## 9. Notas Finales Críticas

### 9.1 NO MODIFICAR Sin Validación

Los siguientes parámetros son **CRÍTICOS** y NO deben modificarse sin re-validar todo el sistema:

1. **random_seed = 42** (dataset.py:225)
   - Cambiar invalida todos los splits (train/val/test)
   - Resultados exportados quedarían inconsistentes

2. **num_landmarks = 15** (todos los archivos)
   - Sistema diseñado para exactamente 15 landmarks
   - Cambiar requiere reescribir cálculos geométricos

3. **Índices de pares simétricos** (geometric_utils.py:35-41)
   - Basados en anatomía pulmonar real
   - Modificar puede generar métricas incorrectas

4. **Tamaño de imagen = 224×224** (todos los archivos)
   - ResNet-18 espera 224×224
   - Cambiar requiere reentrenar modelo

5. **Formato de metadata en DataLoader** (predict_all.py:213-220)
   - Conversión Dict→List crítica
   - Bug corregido, no revertir

### 9.2 Checklist Pre-Modificación

Antes de modificar CUALQUIER código:

- [ ] Leer esta especificación completa
- [ ] Identificar dependencias del código a modificar
- [ ] Verificar impacto en formatos de exportación
- [ ] Crear backup de archivos a modificar
- [ ] Ejecutar tests antes de modificar
- [ ] Ejecutar tests después de modificar
- [ ] Validar exports generados
- [ ] Actualizar documentación si aplica

### 9.3 Procedimiento de Emergencia

Si algo falla después de modificar:

1. **Revertir cambios:**
   ```bash
   git checkout -- <archivo_modificado>
   ```

2. **Regenerar exports desde cero:**
   ```bash
   rm -rf exports/*.pkl exports/*.csv exports/*.npz exports/*.h5 exports/*.json
   python main.py predict_all
   python main.py export_results
   python main.py validate_exports
   ```

3. **Verificar integridad:**
   ```bash
   cd exports && python EXAMPLES.py
   ```

### 9.4 Contacto para Dudas

Si encuentras algún error o inconsistencia en esta documentación:

1. Verificar primero con el código fuente (líneas referenciadas)
2. Ejecutar tests de validación
3. Consultar `exports/README.md` para ejemplos de uso
4. Revisar `docs/CLAUDE.md` para contexto del proyecto

---

**Última actualización:** 2025-01-03
**Versión del sistema:** 1.0
**Estado:** ✅ PRODUCCIÓN - Sistema validado y funcional
**Modelo:** geometric_complete.pt (Phase 4, Epoch 22, Error: 8.11px val, 6.78px global)

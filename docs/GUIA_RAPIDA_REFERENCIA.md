# Guía Rápida de Referencia - Cheat Sheet

## 🚀 Comandos Principales

```bash
# Pipeline completo (3 comandos)
python main.py predict_all          # Generar predicciones (957 imágenes)
python main.py export_results       # Exportar a CSV/NPZ/HDF5/JSON
python main.py validate_exports     # Validar integridad

# Ver ejemplos
cd exports && python EXAMPLES.py
```

---

## 📊 Cargar Datos (Python)

### Opción 1: CSV con pandas (más fácil)
```python
import pandas as pd

df = pd.read_csv('exports/landmarks_complete.csv')

# Filtrar
covid = df[df['category'] == 'COVID']
excellent = df[df['error_avg_px'] < 5.0]
test_set = df[df['split'] == 'test']

# Coordenadas
pred_x1 = df['pred_x1_px'].values  # Primera landmark X en píxeles
```

### Opción 2: NPZ con NumPy (más eficiente)
```python
import numpy as np

data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

# Coordenadas
predictions = data['predictions_pixels']  # (957, 15, 2), [0-224px]
ground_truth = data['ground_truth_pixels']  # (957, 15, 2)

# Metadata
image_ids = data['image_ids']  # Nombres de archivos
categories = data['categories']  # COVID/Normal/Viral_Pneumonia
splits = data['splits']  # train/val/test

# Errores
errors = data['errors_per_sample']  # (957,) error promedio

# Filtrar (IMPORTANTE: comparar con b'...')
test_mask = splits == b'test'
test_predictions = predictions[test_mask]

data.close()
```

### Opción 3: HDF5 (jerárquico)
```python
import h5py

with h5py.File('exports/landmarks_complete.h5', 'r') as f:
    predictions = f['predictions/coordinates_pixels'][:]  # (957, 15, 2)
    errors = f['errors/per_sample'][:]  # (957,)

    # Metadata (convertir bytes a strings)
    image_ids = f['metadata/image_ids'][:].astype(str)

    # Resumen
    total = f['summary'].attrs['total_samples']
    error_mean = f['summary'].attrs['error_mean']
```

---

## 🔢 Conversión de Coordenadas

```python
# Normalizado [0,1] → Píxeles [0-224]
pixels_224 = normalized * 224

# Píxeles [0-224] → Normalizado [0,1]
normalized = pixels_224 / 224

# Píxeles 224×224 → Píxeles 299×299 (imagen original)
pixels_299 = pixels_224 * (299 / 224)

# Píxeles 299×299 → Píxeles 224×224
pixels_224 = pixels_299 * (224 / 299)
```

---

## 📐 Índices de Landmarks (0-based)

```python
# Mediastino (eje central)
MEDIASTINAL = [0, 1, 8, 9, 10]

# Pares simétricos (izq-der)
SYMMETRIC_PAIRS = [
    (2, 3),   # Ápices pulmonares
    (4, 5),   # Hilios
    (6, 7),   # Bases pulmonares
    (11, 12), # Bordes costales superiores
    (13, 14)  # Senos costofrénicos
]

# Contorno torácico (para ROI)
CONTOUR = [2, 4, 6, 14, 13, 7, 5, 3]

# Puntos clave para warping
KEY_POINTS = [2, 3, 6, 7]  # Ápices superiores + Bases inferiores
```

---

## 📁 Estructura de Archivos

```
exports/
├── landmarks_complete.csv     # 957×156, 1.7MB  - Excel, pandas
├── landmarks_complete.npz     # 11 arrays, 379KB - NumPy científico
├── landmarks_complete.h5      # Jerárquico, 475KB - MATLAB, acceso parcial
├── summary.json               # Estadísticas, 2.4KB - Dashboards
├── landmarks_high_quality.csv # Subset <5px, 607KB - Testing
└── README.md                  # Guía completa de uso
```

---

## 🎯 Casos de Uso Frecuentes

### 1. Obtener landmarks de una imagen específica
```python
import numpy as np

data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

# Por índice
idx = 0
landmarks = data['predictions_pixels'][idx]  # (15, 2)

# Por nombre de archivo
image_ids = data['image_ids'].astype(str)
target_id = 'COVID-269'
idx = np.where(image_ids == target_id)[0][0]
landmarks = data['predictions_pixels'][idx]
```

### 2. Filtrar por categoría y calidad
```python
import pandas as pd

df = pd.read_csv('exports/landmarks_complete.csv')

# Solo COVID con error <8.5px
covid_good = df[(df['category'] == 'COVID') & (df['error_avg_px'] < 8.5)]
print(f"Muestras: {len(covid_good)}")

# Extraer coordenadas
coords = covid_good[[f'pred_x{i}_px' for i in range(1,16)] +
                     [f'pred_y{i}_px' for i in range(1,16)]].values
```

### 3. Delaunay Triangulation
```python
from scipy.spatial import Delaunay
import numpy as np

data = np.load('exports/landmarks_complete.npz')
landmarks = data['predictions_pixels'][0]  # (15, 2)

tri = Delaunay(landmarks)
print(f"Triángulos: {len(tri.simplices)}")

# Visualizar
import matplotlib.pyplot as plt
plt.triplot(landmarks[:,0], landmarks[:,1], tri.simplices)
plt.plot(landmarks[:,0], landmarks[:,1], 'ro')
plt.show()
```

### 4. Calcular distancias anatómicas
```python
import numpy as np

data = np.load('exports/landmarks_complete.npz')
landmarks = data['predictions_pixels'][0]  # (15, 2)

# Distancia entre dos landmarks (ej: landmark 1 y 2)
dist = np.linalg.norm(landmarks[0] - landmarks[1])
print(f"Distancia: {dist:.2f} píxeles")

# Matriz de distancias (todos vs todos)
from scipy.spatial.distance import pdist, squareform
dist_matrix = squareform(pdist(landmarks))
print(f"Distancia matriz shape: {dist_matrix.shape}")  # (15, 15)
```

### 5. Exportar subset específico
```python
import pandas as pd

df = pd.read_csv('exports/landmarks_complete.csv')

# Filtrar solo test set con error <5px
subset = df[(df['split'] == 'test') & (df['error_avg_px'] < 5.0)]

# Guardar
subset.to_csv('exports/test_excellent.csv', index=False)
print(f"Guardadas {len(subset)} muestras")
```

---

## ⚠️ Errores Comunes (Quick Fix)

### Error: strings no coinciden en NPZ
```python
# ❌ INCORRECTO
mask = splits == 'test'

# ✅ CORRECTO
mask = splits == b'test'  # Usar bytes
```

### Error: archivo HDF5 cerrado
```python
# ❌ INCORRECTO
with h5py.File('file.h5', 'r') as f:
    data = f['dataset'][:]
print(data)  # OK, data ya está en memoria

# ❌ ESTO FALLA
with h5py.File('file.h5', 'r') as f:
    dataset = f['dataset']  # Referencia, no datos
print(dataset[:])  # ERROR: archivo cerrado

# ✅ CORRECTO
with h5py.File('file.h5', 'r') as f:
    data = f['dataset'][:]  # Cargar en memoria DENTRO del with
print(data)  # OK
```

### Error: Shape incorrecto
```python
# Coordenadas vienen en shape (30,) - convertir a (15,2)
coords_flat = predictions[0]  # (30,)
coords_2d = coords_flat.reshape(15, 2)  # (15, 2)

# O al revés
coords_flat = coords_2d.flatten()  # (15,2) → (30,)
```

---

## 📊 Estadísticas Globales (Referencia)

```python
Total muestras:     957
Error promedio:     6.78px
Error mediana:      5.69px
Error mínimo:       2.04px
Error máximo:       70.28px

Calidad:
  Excelente (<5px):       337 (35.2%)
  Muy bueno (5-8.5px):    425 (44.4%)
  Bueno (8.5-15px):       165 (17.2%)
  Revisar (≥15px):         30 (3.1%)

Splits:
  Train: 669 muestras (error=6.15px)
  Val:   144 muestras (error=8.11px)
  Test:  144 muestras (error=8.37px)

Categorías:
  Normal:           468 imágenes
  COVID:            306 imágenes
  Viral_Pneumonia:  183 imágenes
```

---

## 🔧 Comandos de Diagnóstico

```bash
# Listar archivos exportados
ls -lh exports/

# Verificar estructura CSV
head -5 exports/landmarks_complete.csv

# Ver resumen JSON
cat exports/summary.json

# Diagnosticar sistema completo
python scripts/utilities/diagnose.py  # Si existe
```

---

## 📚 Documentación Completa

| Documento | Contenido |
|-----------|-----------|
| `exports/README.md` | Guía completa de uso de exports |
| `exports/EXAMPLES.py` | 7 ejemplos funcionales |
| `docs/ESPECIFICACION_TECNICA_COMPLETA.md` | Especificaciones técnicas detalladas |
| `docs/WORKFLOW_PROXIMOS_PASOS.md` | Guía para Delaunay, Warping, ROI |
| `docs/TROUBLESHOOTING.md` | Solución de problemas comunes |
| `docs/SISTEMA_EXPORTACION_RESULTADOS.md` | Resumen ejecutivo del sistema |

---

## 🎓 Tips Importantes

1. **Siempre usar `allow_pickle=True` para NPZ:**
   ```python
   data = np.load('file.npz', allow_pickle=True)
   ```

2. **Comparar strings en NPZ con bytes:**
   ```python
   mask = categories == b'COVID'  # No 'COVID'
   ```

3. **Convertir strings en HDF5:**
   ```python
   strings = h5_dataset[:].astype(str)
   ```

4. **Cerrar archivos NPZ después de usar:**
   ```python
   data.close()  # Libera memoria
   ```

5. **Coordenadas píxeles están en rango [0, 224]:**
   - Para imagen original 299×299: multiplicar por 299/224

6. **Random seed = 42 es CRÍTICO:**
   - NO modificar sin re-validar splits

7. **Índices landmarks son 0-based en código:**
   - Landmark 1 anatómico = índice 0 en arrays

---

## 💾 Backup y Recuperación

```bash
# Backup
cp -r exports exports_backup_$(date +%Y%m%d)

# Restaurar
cp -r exports_backup_YYYYMMDD exports

# Regenerar desde cero
rm -rf exports/*.pkl exports/*.csv exports/*.npz exports/*.h5
python main.py predict_all
python main.py export_results
python main.py validate_exports
```

---

**Última actualización:** 2025-01-03
**Imprimir o guardar para referencia rápida**

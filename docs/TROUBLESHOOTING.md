# Troubleshooting - Guía de Solución de Problemas

## 📋 Índice de Problemas Comunes

1. [Errores de Datos y Formato](#1-errores-de-datos-y-formato)
2. [Errores de Exportación](#2-errores-de-exportación)
3. [Errores de Carga de Datos](#3-errores-de-carga-de-datos)
4. [Errores de GPU/CUDA](#4-errores-de-gpucuda)
5. [Errores de Memoria](#5-errores-de-memoria)
6. [Errores de Paths y Archivos](#6-errores-de-paths-y-archivos)
7. [Errores de Formato de Coordenadas](#7-errores-de-formato-de-coordenadas)

---

## 1. Errores de Datos y Formato

### Error 1.1: `TypeError: string indices must be integers, not 'str'`

**Síntoma:**
```
File "predict_all.py", line 355, in _enrich_metadata
    'filename': meta['filename'],
TypeError: string indices must be integers, not 'str'
```

**Causa:**
El DataLoader de PyTorch convierte `List[Dict]` a `Dict[str, List]` automáticamente.

**Solución:**
```python
# ❌ INCORRECTO
for batch_idx, (images, landmarks_gt, metadata_batch) in enumerate(dataloader):
    all_metadata.extend(metadata_batch)  # Falla

# ✅ CORRECTO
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

**Archivo afectado:** `scripts/inference/predict_all.py:213-220`

---

### Error 1.2: `IndexError: list index out of range` en metadata

**Síntoma:**
```
IndexError: list index out of range
```

**Causa:**
Intentar acceder a índice que no existe en lista de metadata.

**Diagnóstico:**
```python
print(f"Metadata length: {len(all_metadata)}")
print(f"Predictions length: {len(all_predictions)}")
# Deben ser iguales
```

**Solución:**
Verificar que el loop sobre batches esté agregando correctamente todas las muestras.

---

## 2. Errores de Exportación

### Error 2.1: `ModuleNotFoundError: No module named 'h5py'`

**Síntoma:**
```
ModuleNotFoundError: No module named 'h5py'
```

**Causa:**
Biblioteca h5py no instalada.

**Solución:**
```bash
pip install h5py
```

**Verificación:**
```python
import h5py
print(h5py.__version__)  # Debe mostrar: 3.15.1 o superior
```

---

### Error 2.2: `ValueError: Invalid group (or file) id`

**Síntoma:**
```
ValueError: Invalid group (or file) id (invalid group (or file) ID)
```

**Causa:**
Intentar acceder a archivo HDF5 cerrado fuera del context manager.

**Solución:**
```python
# ❌ INCORRECTO
with h5py.File('file.h5', 'w') as f:
    # ... crear datasets ...
    pass
print(len(list(f.keys())))  # f está cerrado aquí - ERROR

# ✅ CORRECTO
with h5py.File('file.h5', 'w') as f:
    # ... crear datasets ...
    print(len(list(f.keys())))  # Dentro del context manager - OK
```

**Archivo afectado:** `scripts/export/export_results.py:400`

---

### Error 2.3: CSV con dimensiones incorrectas

**Síntoma:**
```
Expected 156 columns, got 155
```

**Diagnóstico:**
```python
import pandas as pd
df = pd.read_csv('exports/landmarks_complete.csv')
print(f"Shape: {df.shape}")  # Debe ser (957, 156)
print(f"Columnas: {df.columns.tolist()}")
```

**Solución:**
Verificar que todas las columnas se estén agregando correctamente en `export_to_csv()`.

---

## 3. Errores de Carga de Datos

### Error 3.1: Comparación incorrecta con bytes en NPZ

**Síntoma:**
```python
test_mask = splits == 'test'
# Resultado: array([False, False, ...]) - todos False
```

**Causa:**
Los strings en NPZ se almacenan como bytes objects.

**Solución:**
```python
# ❌ INCORRECTO
data = np.load('landmarks_complete.npz')
splits = data['splits']
test_mask = splits == 'test'  # Siempre False

# ✅ OPCIÓN 1: Comparar con bytes
test_mask = splits == b'test'

# ✅ OPCIÓN 2: Convertir a strings
splits_str = splits.astype(str)
test_mask = splits_str == 'test'
```

**Verificación:**
```python
data = np.load('exports/landmarks_complete.npz', allow_pickle=True)
print(f"Tipo de splits[0]: {type(data['splits'][0])}")  # Debe ser: <class 'bytes'>
print(f"Valor: {data['splits'][0]}")  # Debe ser: b'train' o b'val' o b'test'
```

---

### Error 3.2: Strings como bytes en HDF5

**Síntoma:**
```python
image_ids = f['metadata/image_ids'][:]
print(image_ids[0])  # b'COVID-269' (con prefijo b)
```

**Solución:**
```python
# ❌ INCORRECTO
with h5py.File('file.h5', 'r') as f:
    image_ids = f['metadata/image_ids'][:]
    # image_ids[0] = b'COVID-269'

# ✅ CORRECTO
with h5py.File('file.h5', 'r') as f:
    image_ids = f['metadata/image_ids'][:].astype(str)
    # image_ids[0] = 'COVID-269'
```

---

### Error 3.3: `allow_pickle=False` en NPZ

**Síntoma:**
```
ValueError: Object arrays cannot be loaded when allow_pickle=False
```

**Causa:**
NPZ contiene arrays de tipo object (strings) que requieren pickle.

**Solución:**
```python
# ❌ INCORRECTO
data = np.load('landmarks_complete.npz')  # allow_pickle=False por defecto

# ✅ CORRECTO
data = np.load('landmarks_complete.npz', allow_pickle=True)
```

---

## 4. Errores de GPU/CUDA

### Error 4.1: CUDA out of memory

**Síntoma:**
```
RuntimeError: CUDA out of memory. Tried to allocate X MiB
```

**Solución 1: Reducir batch size**
```python
# En scripts/inference/predict_all.py:63
batch_size = 8  # Reducir de 16 a 8
```

**Solución 2: Liberar caché de CUDA**
```python
import torch
torch.cuda.empty_cache()
```

**Solución 3: Usar CPU**
```python
device = 'cpu'
```

---

### Error 4.2: CUDA device not available

**Síntoma:**
```
AssertionError: Torch not compiled with CUDA enabled
```

**Diagnóstico:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device count: {torch.cuda.device_count()}")
```

**Solución:**
El script automáticamente usa CPU si CUDA no está disponible:
```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

---

## 5. Errores de Memoria

### Error 5.1: MemoryError al cargar datos

**Síntoma:**
```
MemoryError: Unable to allocate X MiB for an array
```

**Solución 1: Procesar en chunks**
```python
# Cargar solo parte del dataset
data = np.load('landmarks_complete.npz', mmap_mode='r')  # Memory-mapped
predictions = data['predictions_pixels'][:100]  # Solo primeros 100
```

**Solución 2: Liberar memoria**
```python
import gc
del large_variable
gc.collect()
```

---

### Error 5.2: Too many open files

**Síntoma:**
```
OSError: [Errno 24] Too many open files
```

**Causa:**
DataLoader abre muchos archivos simultáneamente.

**Solución:**
```python
# Reducir num_workers
dataloader = DataLoader(dataset, batch_size=16, num_workers=2)  # Reducir de 4 a 2
```

---

## 6. Errores de Paths y Archivos

### Error 6.1: Archivo no encontrado

**Síntoma:**
```
FileNotFoundError: [Errno 2] No such file or directory: 'exports/predictions_complete.pkl'
```

**Diagnóstico:**
```bash
ls -lh exports/
```

**Solución:**
Ejecutar pipeline desde el principio:
```bash
python main.py predict_all
```

---

### Error 6.2: Permiso denegado

**Síntoma:**
```
PermissionError: [Errno 13] Permission denied: 'exports/landmarks_complete.csv'
```

**Solución:**
```bash
# Verificar permisos
ls -l exports/

# Cambiar permisos si necesario
chmod 644 exports/landmarks_complete.csv
```

---

### Error 6.3: Imagen no encontrada

**Síntoma:**
```
Advertencia: Imagen no encontrada para COVID-269
```

**Diagnóstico:**
```python
from pathlib import Path

image_id = 'COVID-269'
category = 'COVID'
images_dir = Path('data/dataset')

# Buscar imagen
for ext in ['.png', '.jpg', '.jpeg']:
    image_path = images_dir / category / f"{image_id}{ext}"
    print(f"Buscando: {image_path}")
    print(f"Existe: {image_path.exists()}")
```

**Solución:**
Verificar que:
1. El archivo existe en `data/dataset/{category}/`
2. El nombre coincide exactamente (case-sensitive)
3. La extensión es correcta (.png, .jpg, etc.)

---

## 7. Errores de Formato de Coordenadas

### Error 7.1: Coordenadas fuera de rango

**Síntoma:**
```
AssertionError: Coordinates out of range: 250.5 (expected [0, 224])
```

**Diagnóstico:**
```python
data = np.load('exports/landmarks_complete.npz', allow_pickle=True)
predictions_px = data['predictions_pixels']

print(f"Min: {predictions_px.min()}")
print(f"Max: {predictions_px.max()}")
# Debe estar en [0, 224]
```

**Solución:**
Verificar conversión normalizado → píxeles:
```python
# Correcto
pixels = normalized * 224  # [0,1] → [0,224]
```

---

### Error 7.2: Shape incorrecto de coordenadas

**Síntoma:**
```
ValueError: Expected shape (15, 2), got (30,)
```

**Solución:**
```python
# Reshape si necesario
coords_flat = predictions[0]  # Shape: (30,)
coords_2d = coords_flat.reshape(15, 2)  # Shape: (15, 2)
```

---

### Error 7.3: Confusión entre normalizado y píxeles

**Síntoma:**
Landmarks aparecen en posiciones incorrectas.

**Diagnóstico:**
```python
# Verificar rango
print(f"Min: {landmarks.min()}, Max: {landmarks.max()}")

# Si min ≈ 0 y max ≈ 1 → normalizado
# Si min ≈ 0 y max ≈ 224 → píxeles
```

**Solución:**
```python
# Usar el array correcto según necesidad
data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

# Para procesamiento científico (SciPy, etc.)
predictions_norm = data['predictions']  # [0, 1]

# Para visualización en imagen 224×224
predictions_px = data['predictions_pixels']  # [0, 224]

# Para imagen original 299×299
predictions_original = predictions_px * (299 / 224)  # [0, 299]
```

---

## 🔧 Herramientas de Diagnóstico

### Script de Diagnóstico Completo

```python
# scripts/utilities/diagnose.py (CREAR SI NECESARIO)

import numpy as np
import pandas as pd
import h5py
import torch
from pathlib import Path
import json

def diagnose_system():
    """Diagnóstico completo del sistema"""

    print("="*80)
    print("DIAGNÓSTICO DEL SISTEMA")
    print("="*80)

    # 1. Verificar archivos exportados
    print("\n[1] Verificando archivos exportados...")
    exports_dir = Path('exports')
    required_files = [
        'predictions_complete.pkl',
        'landmarks_complete.csv',
        'landmarks_complete.npz',
        'landmarks_complete.h5',
        'summary.json'
    ]

    for filename in required_files:
        filepath = exports_dir / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / 1024 / 1024
            print(f"  ✓ {filename} ({size_mb:.2f} MB)")
        else:
            print(f"  ❌ {filename} FALTANTE")

    # 2. Verificar CSV
    print("\n[2] Verificando CSV...")
    try:
        df = pd.read_csv('exports/landmarks_complete.csv')
        print(f"  ✓ Shape: {df.shape}")
        print(f"  ✓ Columnas: {len(df.columns)}")
        print(f"  ✓ Primeras columnas: {df.columns[:5].tolist()}")
    except Exception as e:
        print(f"  ❌ Error: {e}")

    # 3. Verificar NPZ
    print("\n[3] Verificando NPZ...")
    try:
        data = np.load('exports/landmarks_complete.npz', allow_pickle=True)
        print(f"  ✓ Arrays: {len(data.files)}")
        print(f"  ✓ Predictions shape: {data['predictions'].shape}")
        print(f"  ✓ Predictions range: [{data['predictions'].min():.3f}, {data['predictions'].max():.3f}]")
        print(f"  ✓ Predictions_pixels range: [{data['predictions_pixels'].min():.1f}, {data['predictions_pixels'].max():.1f}]")

        # Verificar tipos
        print(f"  ✓ Tipo de splits[0]: {type(data['splits'][0])}")
        print(f"  ✓ Valor de splits[0]: {data['splits'][0]}")

        data.close()
    except Exception as e:
        print(f"  ❌ Error: {e}")

    # 4. Verificar HDF5
    print("\n[4] Verificando HDF5...")
    try:
        with h5py.File('exports/landmarks_complete.h5', 'r') as f:
            print(f"  ✓ Grupos: {list(f.keys())}")
            print(f"  ✓ Predictions shape: {f['predictions/coordinates'].shape}")
            print(f"  ✓ Total samples: {f['summary'].attrs['total_samples']}")
    except Exception as e:
        print(f"  ❌ Error: {e}")

    # 5. Verificar JSON
    print("\n[5] Verificando JSON...")
    try:
        with open('exports/summary.json', 'r') as f:
            summary = json.load(f)
            print(f"  ✓ Total samples: {summary['total_samples']}")
            print(f"  ✓ Error promedio: {summary['global_statistics']['mean']:.2f}px")
    except Exception as e:
        print(f"  ❌ Error: {e}")

    # 6. Verificar CUDA
    print("\n[6] Verificando CUDA...")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  Device count: {torch.cuda.device_count()}")
        print(f"  Device name: {torch.cuda.get_device_name(0)}")

    # 7. Verificar modelo
    print("\n[7] Verificando modelo...")
    model_path = Path('checkpoints/geometric_complete.pt')
    if model_path.exists():
        size_mb = model_path.stat().st_size / 1024 / 1024
        print(f"  ✓ Modelo existe ({size_mb:.2f} MB)")

        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"  ✓ Época: {checkpoint.get('epoch', 'N/A')}")
            print(f"  ✓ Error pixel: {checkpoint.get('best_pixel_error', 'N/A'):.2f}px")
        except Exception as e:
            print(f"  ❌ Error cargando: {e}")
    else:
        print(f"  ❌ Modelo no encontrado")

    print("\n" + "="*80)
    print("DIAGNÓSTICO COMPLETADO")
    print("="*80)


if __name__ == "__main__":
    diagnose_system()
```

**Ejecutar diagnóstico:**
```bash
cd /home/donrobot/Projects/landmark_prediction_regresion_cnn
python scripts/utilities/diagnose.py
```

---

## 📞 Procedimiento de Emergencia

Si todo falla y no sabes qué hacer:

### Paso 1: Backup

```bash
# Hacer backup de exports existente
cp -r exports exports_backup_$(date +%Y%m%d_%H%M%S)
```

### Paso 2: Limpiar

```bash
# Eliminar todos los exports
rm -rf exports/*.pkl exports/*.csv exports/*.npz exports/*.h5 exports/*.json
```

### Paso 3: Regenerar

```bash
# Regenerar desde cero
python main.py predict_all
python main.py export_results
python main.py validate_exports
```

### Paso 4: Verificar

```bash
# Ejecutar ejemplos
cd exports
python EXAMPLES.py
```

### Paso 5: Si aún falla

Consultar documentación técnica:
- `docs/ESPECIFICACION_TECNICA_COMPLETA.md`
- `docs/WORKFLOW_PROXIMOS_PASOS.md`
- `exports/README.md`

---

## 📚 Referencias Adicionales

- **Especificación técnica completa:** `docs/ESPECIFICACION_TECNICA_COMPLETA.md`
- **Workflow próximos pasos:** `docs/WORKFLOW_PROXIMOS_PASOS.md`
- **Guía de uso de exports:** `exports/README.md`
- **Ejemplos de código:** `exports/EXAMPLES.py`
- **Documentación general:** `README.md`

---

**Última actualización:** 2025-01-03
**Estado:** Documento vivo - actualizar según nuevos problemas encontrados

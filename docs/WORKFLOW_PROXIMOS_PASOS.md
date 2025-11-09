# Workflow para Próximos Pasos - Delaunay, Warping y ROI

## 📋 Objetivo

Este documento describe **EXACTAMENTE** cómo usar los landmarks exportados para:
1. Triangulación de Delaunay
2. Warping de imágenes
3. Extracción de ROI normalizada
4. Preparación para clasificación

---

## 🗺️ Roadmap Completo

```
ESTADO ACTUAL (✅ COMPLETADO)
├─ Modelo entrenado (geometric_complete.pt, 8.13px error)
├─ 957 predicciones generadas
└─ Exports en 4 formatos (CSV, NPZ, HDF5, JSON)

↓

FASE 1: Triangulación de Delaunay (PRÓXIMO PASO)
├─ Implementar triangulación por imagen
├─ Validar triángulos generados
├─ Visualizar triangulación sobre imagen
└─ Exportar triángulos por muestra

↓

FASE 2: Warping de Imágenes
├─ Definir ROI target (rectángulo normalizado)
├─ Calcular transformación afín/perspectiva
├─ Aplicar warping usando triangulación
└─ Guardar imágenes warpeadas

↓

FASE 3: Extracción de ROI
├─ Extraer región de interés de imagen warpeada
├─ Normalizar tamaño de ROI
├─ Aplicar pre-procesamiento para clasificador
└─ Guardar ROIs en estructura para entrenamiento

↓

FASE 4: Clasificación (OBJETIVO FINAL)
├─ Entrenar clasificador con ROIs warpeadas
├─ Evaluar vs. clasificación sin warping
├─ Comparar vs. clasificación con landmarks directos
└─ Análisis de resultados
```

---

## 📊 Datos Disponibles - Punto de Partida

### Ubicación de Datos

```
exports/
├── landmarks_complete.npz       ✅ USAR ESTE (más eficiente)
├── landmarks_complete.csv       ✅ Alternativa con pandas
├── landmarks_complete.h5        ✅ Alternativa para MATLAB
└── landmarks_high_quality.csv   ✅ Subset <5px para testing inicial
```

### Estructura de Coordenadas

```python
import numpy as np

# Cargar datos
data = np.load('exports/landmarks_complete.npz', allow_pickle=True)

# DATOS CRÍTICOS PARA DELAUNAY Y WARPING
predictions_pixels = data['predictions_pixels']  # Shape: (957, 15, 2)
                                                 # Rango: [0, 224] píxeles
                                                 # Formato: (N, num_landmarks, [x,y])

image_ids = data['image_ids']                    # Shape: (957,)
                                                 # Formato: array([b'COVID-269', ...])

categories = data['categories']                  # Shape: (957,)
                                                 # Valores: b'COVID', b'Normal', b'Viral_Pneumonia'

splits = data['splits']                          # Shape: (957,)
                                                 # Valores: b'train', b'val', b'test'

# EJEMPLO: Seleccionar una muestra
sample_idx = 0
landmarks = predictions_pixels[sample_idx]      # Shape: (15, 2)
image_id = image_ids[sample_idx].decode()       # 'COVID-269'
category = categories[sample_idx].decode()      # 'COVID'

print(f"Muestra: {image_id}")
print(f"Landmarks shape: {landmarks.shape}")
print(f"Landmark 1 (ápice): x={landmarks[0,0]:.1f}, y={landmarks[0,1]:.1f}")
```

### Índices Anatómicos Importantes

```python
# ESTOS ÍNDICES SON CRÍTICOS PARA DEFINIR ROI
# (Índices 0-based en el código)

# MEDIASTINO (eje central, útil para alineación)
MEDIASTINAL_IDX = [0, 1, 8, 9, 10]

# PARES SIMÉTRICOS (útil para validación de simetría)
SYMMETRIC_PAIRS = [
    (2, 3),   # Ápices pulmonares
    (4, 5),   # Hilios
    (6, 7),   # Bases pulmonares
    (11, 12), # Bordes costales superiores
    (13, 14)  # Senos costofrénicos
]

# CONTORNO APROXIMADO DEL TÓRAX (útil para ROI)
THORACIC_CONTOUR_IDX = [2, 4, 6, 14, 13, 7, 5, 3]  # Orden antihorario

# PUNTOS CLAVE PARA WARPING (propuesta)
# Opción 1: Usar solo 4 puntos esquina (más simple)
CORNER_POINTS_IDX = [2, 3, 6, 7]  # Ápices superiores + Bases inferiores

# Opción 2: Usar 6 puntos (más preciso)
KEY_POINTS_IDX = [2, 3, 4, 5, 6, 7]  # Ápices + Hilios + Bases
```

---

## 🔺 FASE 1: Triangulación de Delaunay

### 1.1 Implementación Básica

```python
# scripts/delaunay/triangulate.py (CREAR ESTE ARCHIVO)

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

class LandmarkTriangulator:
    """
    Triangulador de Delaunay para landmarks pulmonares
    """

    def __init__(self, landmarks_file='exports/landmarks_complete.npz'):
        """
        Args:
            landmarks_file: Ruta al archivo NPZ con landmarks
        """
        self.data = np.load(landmarks_file, allow_pickle=True)
        self.predictions = self.data['predictions_pixels']  # (N, 15, 2)
        self.image_ids = self.data['image_ids']
        self.categories = self.data['categories']

    def triangulate_sample(self, sample_idx):
        """
        Triangular landmarks de una muestra específica

        Args:
            sample_idx: Índice de la muestra (0-956)

        Returns:
            tri: Objeto Delaunay
            landmarks: Coordenadas (15, 2)
        """
        landmarks = self.predictions[sample_idx]  # (15, 2)

        # Crear triangulación de Delaunay
        tri = Delaunay(landmarks)

        return tri, landmarks

    def get_triangles(self, tri, landmarks):
        """
        Obtener triángulos como coordenadas

        Args:
            tri: Objeto Delaunay
            landmarks: Coordenadas (15, 2)

        Returns:
            triangles: Lista de triángulos, cada uno con 3 puntos (x,y)
        """
        triangles = []
        for simplex in tri.simplices:
            triangle = landmarks[simplex]  # (3, 2)
            triangles.append(triangle)

        return triangles

    def visualize_triangulation(self, sample_idx, save_path=None):
        """
        Visualizar triangulación sobre imagen

        Args:
            sample_idx: Índice de muestra
            save_path: Ruta para guardar (opcional)
        """
        tri, landmarks = self.triangulate_sample(sample_idx)
        image_id = self.image_ids[sample_idx].decode()

        # Crear figura
        fig, ax = plt.subplots(figsize=(10, 10))

        # Dibujar triángulos
        ax.triplot(landmarks[:, 0], landmarks[:, 1], tri.simplices, 'b-', linewidth=0.5, alpha=0.5)

        # Dibujar landmarks
        ax.plot(landmarks[:, 0], landmarks[:, 1], 'ro', markersize=8)

        # Etiquetar landmarks
        for i, (x, y) in enumerate(landmarks):
            ax.text(x, y, f'{i+1}', fontsize=8, ha='right', va='bottom')

        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)  # Invertir Y para coincidir con imagen
        ax.set_aspect('equal')
        ax.set_title(f'Delaunay Triangulation - {image_id}')
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Guardado: {save_path}")
        else:
            plt.show()

        plt.close()

    def visualize_on_image(self, sample_idx, images_dir='data/dataset', save_path=None):
        """
        Visualizar triangulación SOBRE imagen real

        Args:
            sample_idx: Índice de muestra
            images_dir: Directorio con imágenes
            save_path: Ruta para guardar
        """
        tri, landmarks = self.triangulate_sample(sample_idx)
        image_id = self.image_ids[sample_idx].decode()
        category = self.categories[sample_idx].decode()

        # Buscar imagen
        image_path = self._find_image(image_id, category, images_dir)
        if image_path is None:
            print(f"❌ Imagen no encontrada: {image_id}")
            return

        # Cargar y redimensionar imagen a 224×224
        img = cv2.imread(str(image_path))
        img = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Dibujar en imagen
        img_with_tri = img_rgb.copy()

        # Dibujar triángulos
        for simplex in tri.simplices:
            pts = landmarks[simplex].astype(np.int32)
            cv2.polylines(img_with_tri, [pts], isClosed=True, color=(0, 255, 0), thickness=1)

        # Dibujar landmarks
        for x, y in landmarks:
            cv2.circle(img_with_tri, (int(x), int(y)), 3, (255, 0, 0), -1)

        # Mostrar
        plt.figure(figsize=(10, 10))
        plt.imshow(img_with_tri)
        plt.title(f'Triangulación - {image_id} ({category})')
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Guardado: {save_path}")
        else:
            plt.show()

        plt.close()

    def _find_image(self, image_id, category, images_dir):
        """Buscar imagen en subdirectorios"""
        images_dir = Path(images_dir)
        category_dir = images_dir / category

        for ext in ['.png', '.jpg', '.jpeg']:
            image_path = category_dir / f"{image_id}{ext}"
            if image_path.exists():
                return image_path

        return None

    def export_all_triangulations(self, output_file='exports/triangulations.npz'):
        """
        Exportar todas las triangulaciones

        Args:
            output_file: Archivo de salida NPZ
        """
        all_simplices = []
        all_neighbors = []

        print(f"Triangulando {len(self.predictions)} muestras...")

        for i in range(len(self.predictions)):
            tri, _ = self.triangulate_sample(i)
            all_simplices.append(tri.simplices)
            all_neighbors.append(tri.neighbors)

            if (i + 1) % 100 == 0:
                print(f"  Procesadas: {i+1}/{len(self.predictions)}")

        # Guardar
        np.savez_compressed(
            output_file,
            simplices=np.array(all_simplices, dtype=object),
            neighbors=np.array(all_neighbors, dtype=object),
            image_ids=self.image_ids,
            landmarks=self.predictions
        )

        print(f"✅ Guardado: {output_file}")


# USO
if __name__ == "__main__":
    triangulator = LandmarkTriangulator()

    # Ejemplo 1: Triangular y visualizar una muestra
    sample_idx = 0
    tri, landmarks = triangulator.triangulate_sample(sample_idx)
    print(f"Triángulos generados: {len(tri.simplices)}")

    # Ejemplo 2: Visualizar sobre imagen
    triangulator.visualize_on_image(0, save_path='outputs/triangulation_sample0.png')

    # Ejemplo 3: Exportar todas las triangulaciones
    triangulator.export_all_triangulations()
```

### 1.2 Validación de Triangulación

```python
# scripts/delaunay/validate_triangulation.py (CREAR)

def validate_triangulation(tri, landmarks):
    """
    Validar que triangulación es válida

    Args:
        tri: Objeto Delaunay
        landmarks: Coordenadas (N, 2)

    Returns:
        bool: True si válida
        dict: Estadísticas
    """
    stats = {
        'num_points': len(landmarks),
        'num_triangles': len(tri.simplices),
        'num_edges': len(tri.simplices) * 3 // 2,  # Aproximado
    }

    # Validar que no hay triángulos degenerados
    degenerate_count = 0
    for simplex in tri.simplices:
        pts = landmarks[simplex]
        area = 0.5 * abs(
            pts[0,0] * (pts[1,1] - pts[2,1]) +
            pts[1,0] * (pts[2,1] - pts[0,1]) +
            pts[2,0] * (pts[0,1] - pts[1,1])
        )
        if area < 1e-6:  # Triángulo muy pequeño
            degenerate_count += 1

    stats['degenerate_triangles'] = degenerate_count
    stats['is_valid'] = degenerate_count == 0

    return stats['is_valid'], stats
```

---

## 🎨 FASE 2: Warping de Imágenes

### 2.1 Definir ROI Target

**Objetivo:** Normalizar todas las imágenes a un rectángulo estándar para comparación.

```python
# scripts/warping/warp_images.py (CREAR)

import numpy as np
import cv2
from pathlib import Path

class LandmarkWarper:
    """
    Warping de imágenes usando landmarks
    """

    def __init__(self, landmarks_file='exports/landmarks_complete.npz'):
        self.data = np.load(landmarks_file, allow_pickle=True)
        self.predictions = self.data['predictions_pixels']
        self.image_ids = self.data['image_ids']
        self.categories = self.data['categories']

        # Definir ROI target (rectángulo normalizado)
        self.target_roi_size = (200, 200)  # Ancho × Alto

    def define_target_roi(self):
        """
        Definir ROI target estándar

        Returns:
            target_points: Puntos del rectángulo target (4, 2)
        """
        w, h = self.target_roi_size

        # Rectángulo estándar (esquinas)
        target_points = np.array([
            [0, 0],       # Top-left
            [w, 0],       # Top-right
            [0, h],       # Bottom-left
            [w, h]        # Bottom-right
        ], dtype=np.float32)

        return target_points

    def select_source_points(self, landmarks):
        """
        Seleccionar 4 puntos fuente de landmarks

        Args:
            landmarks: Array (15, 2)

        Returns:
            source_points: Puntos seleccionados (4, 2)
        """
        # Opción 1: Usar ápices y bases (más simple)
        # Índices: 2,3 (ápices), 6,7 (bases)
        source_indices = [2, 3, 6, 7]

        # Reordenar para coincidir con target
        # [top-left, top-right, bottom-left, bottom-right]
        reorder = [0, 1, 2, 3]  # Ya están en orden correcto

        source_points = landmarks[source_indices]

        # Asegurar orden correcto: TL, TR, BL, BR
        # Separar en top (menor y) y bottom (mayor y)
        top_pts = source_points[[0, 1]]  # Ápices
        bottom_pts = source_points[[2, 3]]  # Bases

        # Ordenar por x (left=menor x, right=mayor x)
        top_sorted = top_pts[np.argsort(top_pts[:, 0])]
        bottom_sorted = bottom_pts[np.argsort(bottom_pts[:, 0])]

        # Construir en orden: TL, TR, BL, BR
        source_points = np.array([
            top_sorted[0],     # Top-left
            top_sorted[1],     # Top-right
            bottom_sorted[0],  # Bottom-left
            bottom_sorted[1]   # Bottom-right
        ], dtype=np.float32)

        return source_points

    def warp_image_affine(self, image, landmarks):
        """
        Warp imagen usando transformación afín (4 puntos)

        Args:
            image: Imagen BGR (H, W, 3)
            landmarks: Landmarks (15, 2)

        Returns:
            warped: Imagen warpeada
            matrix: Matriz de transformación
        """
        source_points = self.select_source_points(landmarks)
        target_points = self.define_target_roi()

        # Calcular matriz de transformación
        # Usar solo 3 puntos para transformación afín
        M = cv2.getAffineTransform(source_points[:3], target_points[:3])

        # Aplicar warping
        warped = cv2.warpAffine(image, M, self.target_roi_size)

        return warped, M

    def warp_image_perspective(self, image, landmarks):
        """
        Warp imagen usando transformación perspectiva (4 puntos)

        Args:
            image: Imagen BGR (H, W, 3)
            landmarks: Landmarks (15, 2)

        Returns:
            warped: Imagen warpeada
            matrix: Matriz de transformación
        """
        source_points = self.select_source_points(landmarks)
        target_points = self.define_target_roi()

        # Calcular matriz de transformación perspectiva
        M = cv2.getPerspectiveTransform(source_points, target_points)

        # Aplicar warping
        warped = cv2.warpPerspective(image, M, self.target_roi_size)

        return warped, M

    def warp_sample(self, sample_idx, images_dir='data/dataset',
                   method='perspective', save_path=None):
        """
        Warp una muestra específica

        Args:
            sample_idx: Índice de muestra
            images_dir: Directorio con imágenes
            method: 'affine' o 'perspective'
            save_path: Ruta para guardar

        Returns:
            warped: Imagen warpeada
        """
        landmarks = self.predictions[sample_idx]
        image_id = self.image_ids[sample_idx].decode()
        category = self.categories[sample_idx].decode()

        # Cargar imagen
        image_path = self._find_image(image_id, category, images_dir)
        if image_path is None:
            print(f"❌ Imagen no encontrada: {image_id}")
            return None

        img = cv2.imread(str(image_path))
        img = cv2.resize(img, (224, 224))

        # Aplicar warping
        if method == 'affine':
            warped, M = self.warp_image_affine(img, landmarks)
        elif method == 'perspective':
            warped, M = self.warp_image_perspective(img, landmarks)
        else:
            raise ValueError(f"Método no válido: {method}")

        # Guardar si se especifica
        if save_path:
            cv2.imwrite(str(save_path), warped)
            print(f"Guardado: {save_path}")

        return warped

    def _find_image(self, image_id, category, images_dir):
        """Buscar imagen"""
        images_dir = Path(images_dir)
        category_dir = images_dir / category

        for ext in ['.png', '.jpg', '.jpeg']:
            image_path = category_dir / f"{image_id}{ext}"
            if image_path.exists():
                return image_path
        return None

    def warp_all_dataset(self, output_dir='data/warped_images', method='perspective'):
        """
        Warp todo el dataset

        Args:
            output_dir: Directorio de salida
            method: Método de warping
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        print(f"Warping {len(self.predictions)} imágenes...")

        for i in range(len(self.predictions)):
            image_id = self.image_ids[i].decode()
            category = self.categories[i].decode()

            # Crear subdirectorio por categoría
            category_dir = output_dir / category
            category_dir.mkdir(exist_ok=True)

            # Warp y guardar
            save_path = category_dir / f"{image_id}_warped.png"
            self.warp_sample(i, save_path=save_path, method=method)

            if (i + 1) % 100 == 0:
                print(f"  Procesadas: {i+1}/{len(self.predictions)}")

        print(f"✅ Warping completado: {output_dir}")


# USO
if __name__ == "__main__":
    warper = LandmarkWarper()

    # Ejemplo 1: Warp una muestra
    warped = warper.warp_sample(0, save_path='outputs/warped_sample0.png')

    # Ejemplo 2: Warp todo el dataset
    warper.warp_all_dataset()
```

---

## 📦 FASE 3: Extracción de ROI

### 3.1 Implementación

```python
# scripts/roi/extract_roi.py (CREAR)

import numpy as np
import cv2
from pathlib import Path

class ROIExtractor:
    """
    Extractor de ROI desde imágenes warpeadas
    """

    def __init__(self, warped_dir='data/warped_images',
                 landmarks_file='exports/landmarks_complete.npz'):
        self.warped_dir = Path(warped_dir)
        self.data = np.load(landmarks_file, allow_pickle=True)
        self.image_ids = self.data['image_ids']
        self.categories = self.data['categories']
        self.splits = self.data['splits']

        # Configuración de ROI
        self.roi_size = (128, 128)  # Tamaño final de ROI

    def extract_roi(self, warped_image, roi_config=None):
        """
        Extraer ROI de imagen warpeada

        Args:
            warped_image: Imagen warpeada (H, W, 3)
            roi_config: Dict con configuración (opcional)

        Returns:
            roi: ROI extraída
        """
        if roi_config is None:
            # Usar región central por defecto
            h, w = warped_image.shape[:2]
            margin = 20
            x1, y1 = margin, margin
            x2, y2 = w - margin, h - margin
        else:
            x1 = roi_config.get('x1', 0)
            y1 = roi_config.get('y1', 0)
            x2 = roi_config.get('x2', warped_image.shape[1])
            y2 = roi_config.get('y2', warped_image.shape[0])

        # Extraer ROI
        roi = warped_image[y1:y2, x1:x2]

        # Redimensionar a tamaño estándar
        roi = cv2.resize(roi, self.roi_size)

        return roi

    def preprocess_roi(self, roi):
        """
        Pre-procesar ROI para clasificador

        Args:
            roi: ROI (H, W, 3)

        Returns:
            processed: ROI procesada
        """
        # Convertir a escala de grises
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Ecualización de histograma
        equalized = cv2.equalizeHist(gray)

        # Normalizar [0, 255] → [0, 1]
        normalized = equalized.astype(np.float32) / 255.0

        return normalized

    def extract_all_rois(self, output_dir='data/rois', preprocess=True):
        """
        Extraer ROIs de todas las imágenes warpeadas

        Args:
            output_dir: Directorio de salida
            preprocess: Si aplicar pre-procesamiento
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        print(f"Extrayendo ROIs de {len(self.image_ids)} imágenes...")

        for i in range(len(self.image_ids)):
            image_id = self.image_ids[i].decode()
            category = self.categories[i].decode()
            split = self.splits[i].decode()

            # Buscar imagen warpeada
            warped_path = self.warped_dir / category / f"{image_id}_warped.png"
            if not warped_path.exists():
                print(f"⚠ No encontrada: {warped_path}")
                continue

            # Cargar imagen warpeada
            warped = cv2.imread(str(warped_path))

            # Extraer ROI
            roi = self.extract_roi(warped)

            # Pre-procesar si se especifica
            if preprocess:
                roi = self.preprocess_roi(roi)

            # Crear estructura de directorios: split/category/
            split_dir = output_dir / split / category
            split_dir.mkdir(exist_ok=True, parents=True)

            # Guardar ROI
            save_path = split_dir / f"{image_id}_roi.npy"
            np.save(save_path, roi)

            if (i + 1) % 100 == 0:
                print(f"  Procesadas: {i+1}/{len(self.image_ids)}")

        print(f"✅ ROIs extraídas: {output_dir}")

        # Generar resumen
        self._generate_summary(output_dir)

    def _generate_summary(self, output_dir):
        """Generar resumen de ROIs extraídas"""
        summary = {
            'total_rois': 0,
            'by_split': {},
            'by_category': {}
        }

        for split in ['train', 'val', 'test']:
            split_dir = output_dir / split
            if not split_dir.exists():
                continue

            split_count = 0
            for category in ['COVID', 'Normal', 'Viral_Pneumonia']:
                category_dir = split_dir / category
                if not category_dir.exists():
                    continue

                count = len(list(category_dir.glob('*.npy')))
                split_count += count

                if category not in summary['by_category']:
                    summary['by_category'][category] = 0
                summary['by_category'][category] += count

            summary['by_split'][split] = split_count
            summary['total_rois'] += split_count

        # Mostrar resumen
        print("\n" + "="*60)
        print("RESUMEN DE ROIs EXTRAÍDAS")
        print("="*60)
        print(f"Total: {summary['total_rois']} ROIs")
        print(f"\nPor split:")
        for split, count in summary['by_split'].items():
            print(f"  {split}: {count}")
        print(f"\nPor categoría:")
        for category, count in summary['by_category'].items():
            print(f"  {category}: {count}")


# USO
if __name__ == "__main__":
    extractor = ROIExtractor()

    # Extraer todas las ROIs
    extractor.extract_all_rois(preprocess=True)
```

---

## 🎯 FASE 4: Clasificación (Objetivo Final)

### 4.1 Dataset de ROIs

```python
# src/data/roi_dataset.py (CREAR)

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

class ROIDataset(Dataset):
    """
    Dataset de ROIs para clasificación
    """

    def __init__(self, rois_dir, split='train', transform=None):
        """
        Args:
            rois_dir: Directorio con ROIs (data/rois/)
            split: 'train', 'val', 'test'
            transform: Transformaciones (opcional)
        """
        self.rois_dir = Path(rois_dir) / split
        self.transform = transform

        # Mapeo de categorías
        self.class_to_idx = {
            'Normal': 0,
            'Viral_Pneumonia': 1,
            'COVID': 2
        }

        # Cargar samples
        self.samples = self._load_samples()

    def _load_samples(self):
        """Cargar lista de samples"""
        samples = []

        for category, label in self.class_to_idx.items():
            category_dir = self.rois_dir / category
            if not category_dir.exists():
                continue

            for roi_file in category_dir.glob('*.npy'):
                samples.append({
                    'path': roi_file,
                    'label': label,
                    'category': category
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Cargar ROI
        roi = np.load(sample['path'])

        # Convertir a tensor
        roi_tensor = torch.from_numpy(roi).unsqueeze(0)  # Add channel dim

        # Aplicar transformaciones si hay
        if self.transform:
            roi_tensor = self.transform(roi_tensor)

        return roi_tensor, sample['label']


def create_roi_dataloaders(rois_dir='data/rois', batch_size=32):
    """
    Crear DataLoaders para ROIs

    Args:
        rois_dir: Directorio con ROIs
        batch_size: Tamaño del batch

    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = ROIDataset(rois_dir, split='train')
    val_dataset = ROIDataset(rois_dir, split='val')
    test_dataset = ROIDataset(rois_dir, split='test')

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader
```

---

## 📂 Estructura de Directorios Esperada

```
landmark_prediction_regresion_cnn/
│
├── data/
│   ├── dataset/                      # Original (existente)
│   │   ├── COVID/
│   │   ├── Normal/
│   │   └── Viral_Pneumonia/
│   │
│   ├── warped_images/                # GENERAR en Fase 2
│   │   ├── COVID/
│   │   ├── Normal/
│   │   └── Viral_Pneumonia/
│   │
│   └── rois/                         # GENERAR en Fase 3
│       ├── train/
│       │   ├── COVID/
│       │   ├── Normal/
│       │   └── Viral_Pneumonia/
│       ├── val/
│       │   ├── COVID/
│       │   ├── Normal/
│       │   └── Viral_Pneumonia/
│       └── test/
│           ├── COVID/
│           ├── Normal/
│           └── Viral_Pneumonia/
│
├── exports/
│   ├── landmarks_complete.npz        # ✅ EXISTENTE
│   ├── triangulations.npz            # GENERAR en Fase 1
│   └── warping_metadata.json         # GENERAR en Fase 2
│
├── scripts/
│   ├── delaunay/                     # CREAR
│   │   ├── triangulate.py
│   │   └── validate_triangulation.py
│   ├── warping/                      # CREAR
│   │   └── warp_images.py
│   └── roi/                          # CREAR
│       └── extract_roi.py
│
├── outputs/                          # CREAR para visualizaciones
│   ├── triangulations/
│   ├── warped_samples/
│   └── roi_samples/
│
└── src/
    └── data/
        └── roi_dataset.py            # CREAR
```

---

## ✅ Checklist de Implementación

### Fase 1: Delaunay
- [ ] Crear `scripts/delaunay/triangulate.py`
- [ ] Implementar `LandmarkTriangulator`
- [ ] Ejecutar triangulación en muestra de prueba
- [ ] Validar triángulos generados
- [ ] Visualizar sobre imagen
- [ ] Exportar todas las triangulaciones
- [ ] Verificar: `exports/triangulations.npz` existe

### Fase 2: Warping
- [ ] Crear `scripts/warping/warp_images.py`
- [ ] Implementar `LandmarkWarper`
- [ ] Definir ROI target (200×200)
- [ ] Seleccionar 4 puntos fuente
- [ ] Probar warping afín vs perspectiva
- [ ] Warp muestra de prueba
- [ ] Warp dataset completo
- [ ] Verificar: `data/warped_images/` con 957 imágenes

### Fase 3: ROI Extraction
- [ ] Crear `scripts/roi/extract_roi.py`
- [ ] Implementar `ROIExtractor`
- [ ] Definir región de ROI
- [ ] Implementar pre-procesamiento
- [ ] Extraer ROI de muestra
- [ ] Extraer todas las ROIs
- [ ] Verificar: `data/rois/` con estructura train/val/test

### Fase 4: Clasificación
- [ ] Crear `src/data/roi_dataset.py`
- [ ] Implementar `ROIDataset`
- [ ] Crear DataLoaders
- [ ] Entrenar clasificador simple (baseline)
- [ ] Evaluar en test set
- [ ] Comparar con clasificación directa

---

## 🎓 Notas Importantes

### Puntos Clave para Warping

1. **Orden de puntos es CRÍTICO:**
   - Source y target deben estar en el mismo orden
   - Orden recomendado: Top-Left, Top-Right, Bottom-Left, Bottom-Right

2. **Afín vs Perspectiva:**
   - **Afín**: Usa 3 puntos, preserva líneas paralelas, más simple
   - **Perspectiva**: Usa 4 puntos, permite corrección de perspectiva, más flexible

3. **Tamaño de ROI target:**
   - Empezar con 200×200 para warping
   - Redimensionar a 128×128 para clasificación
   - Ajustar según necesidad del clasificador

### Validación de Cada Fase

Después de completar cada fase, verificar:

```bash
# Fase 1: Triangulación
python scripts/delaunay/triangulate.py
# ✓ Verificar: outputs/triangulation_sample0.png
# ✓ Verificar: exports/triangulations.npz (tamaño ~2MB)

# Fase 2: Warping
python scripts/warping/warp_images.py
# ✓ Verificar: outputs/warped_sample0.png
# ✓ Verificar: data/warped_images/ con 957 imágenes

# Fase 3: ROI
python scripts/roi/extract_roi.py
# ✓ Verificar: data/rois/train/ tiene ~669 ROIs
# ✓ Verificar: data/rois/val/ tiene ~144 ROIs
# ✓ Verificar: data/rois/test/ tiene ~144 ROIs
```

---

**Última actualización:** 2025-01-03
**Estado:** Documentación completa para implementación
**Próximo paso:** Implementar Fase 1 (Triangulación)

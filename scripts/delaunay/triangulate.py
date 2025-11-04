"""
Delaunay Triangulation for Medical Lung Landmarks

This module implements the LandmarkTriangulator class for generating
Delaunay triangulations of predicted lung landmarks.
"""

import numpy as np
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
import cv2
from pathlib import Path


class LandmarkTriangulator:
    """
    Triangulador de Delaunay para landmarks pulmonares

    Carga predicciones de landmarks desde NPZ y genera triangulaciones
    de Delaunay para preparar datos para warping geométrico.
    """

    def __init__(self, landmarks_file='exports/landmarks_complete.npz'):
        """
        Inicializar triangulador

        Args:
            landmarks_file: Ruta al archivo NPZ con landmarks predichos
        """
        print(f"Cargando datos desde: {landmarks_file}")
        self.data = np.load(landmarks_file, allow_pickle=True)

        # Cargar predicciones en píxeles [0, 224]
        self.predictions = self.data['predictions_pixels']  # (N, 15, 2)

        # Convertir bytes strings a strings normales
        self.image_ids = np.array([img_id.decode() if isinstance(img_id, bytes) else img_id
                                   for img_id in self.data['image_ids']])
        self.categories = np.array([cat.decode() if isinstance(cat, bytes) else cat
                                   for cat in self.data['categories']])

        print(f"✓ Cargadas {len(self.predictions)} muestras")
        print(f"  - Shape landmarks: {self.predictions.shape}")
        print(f"  - Categorías: {np.unique(self.categories)}")

    def triangulate_sample(self, sample_idx):
        """
        Triangular landmarks de una muestra específica usando Delaunay

        Args:
            sample_idx: Índice de la muestra (0 a N-1)

        Returns:
            tri: Objeto scipy.spatial.Delaunay
            landmarks: Coordenadas (15, 2) en píxeles
        """
        if sample_idx < 0 or sample_idx >= len(self.predictions):
            raise ValueError(f"Índice inválido: {sample_idx}. Debe estar en [0, {len(self.predictions)-1}]")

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
        Visualizar triangulación básica (sin imagen de fondo)

        Args:
            sample_idx: Índice de muestra
            save_path: Ruta para guardar (opcional)
        """
        tri, landmarks = self.triangulate_sample(sample_idx)
        image_id = self.image_ids[sample_idx]
        category = self.categories[sample_idx]

        # Crear figura
        fig, ax = plt.subplots(figsize=(10, 10))

        # Dibujar triángulos
        ax.triplot(landmarks[:, 0], landmarks[:, 1], tri.simplices,
                  'b-', linewidth=0.5, alpha=0.5)

        # Dibujar landmarks
        ax.plot(landmarks[:, 0], landmarks[:, 1], 'ro', markersize=8)

        # Etiquetar landmarks (1-based para coincidir con documentación médica)
        for i, (x, y) in enumerate(landmarks):
            ax.text(x, y, f'{i+1}', fontsize=8, ha='right', va='bottom',
                   color='red', fontweight='bold')

        ax.set_xlim(0, 224)
        ax.set_ylim(224, 0)  # Invertir Y para coincidir con sistema de imagen
        ax.set_aspect('equal')
        ax.set_title(f'Delaunay Triangulation - {image_id} ({category})')
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Guardado: {save_path}")
        else:
            plt.show()

        plt.close()

    def visualize_on_image(self, sample_idx, images_dir='data/dataset', save_path=None):
        """
        Visualizar triangulación SOBRE imagen real de radiografía

        Args:
            sample_idx: Índice de muestra
            images_dir: Directorio raíz con imágenes
            save_path: Ruta para guardar (opcional)
        """
        tri, landmarks = self.triangulate_sample(sample_idx)
        image_id = self.image_ids[sample_idx]
        category = self.categories[sample_idx]

        # Buscar imagen
        image_path = self._find_image(image_id, category, images_dir)
        if image_path is None:
            print(f"  ❌ Imagen no encontrada: {image_id}")
            print(f"     Buscado en: {images_dir}/{category}/{image_id}.png")
            return

        # Cargar y redimensionar imagen a 224×224
        img = cv2.imread(str(image_path))
        img = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Dibujar triangulación en imagen
        img_with_tri = img_rgb.copy()

        # Dibujar triángulos (verde semitransparente)
        for simplex in tri.simplices:
            pts = landmarks[simplex].astype(np.int32)
            cv2.polylines(img_with_tri, [pts], isClosed=True,
                         color=(0, 255, 0), thickness=1)

        # Dibujar landmarks (rojo)
        for i, (x, y) in enumerate(landmarks):
            cv2.circle(img_with_tri, (int(x), int(y)), 3, (255, 0, 0), -1)
            # Agregar número de landmark
            cv2.putText(img_with_tri, str(i+1), (int(x)+5, int(y)-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Mostrar
        plt.figure(figsize=(10, 10))
        plt.imshow(img_with_tri)
        plt.title(f'Triangulación - {image_id} ({category})\n{len(tri.simplices)} triángulos')
        plt.axis('off')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"  Guardado: {save_path}")
        else:
            plt.show()

        plt.close()

    def _find_image(self, image_id, category, images_dir):
        """
        Buscar imagen en subdirectorios por categoría

        Args:
            image_id: ID de imagen (ej: "COVID-269")
            category: Categoría médica (COVID, Normal, Viral_Pneumonia)
            images_dir: Directorio raíz

        Returns:
            Path o None si no se encuentra
        """
        images_dir = Path(images_dir)
        category_dir = images_dir / category

        # Intentar diferentes extensiones
        for ext in ['.png', '.jpg', '.jpeg', '.PNG', '.JPG']:
            image_path = category_dir / f"{image_id}{ext}"
            if image_path.exists():
                return image_path

        return None

    def export_all_triangulations(self, output_file='exports/triangulations.npz'):
        """
        Exportar todas las triangulaciones a archivo NPZ

        Genera triangulaciones Delaunay para todas las muestras y las
        exporta en formato comprimido NPZ para uso en Fase 2 (Warping).

        Args:
            output_file: Ruta del archivo de salida

        Returns:
            dict: Estadísticas de exportación
        """
        all_simplices = []
        all_neighbors = []

        print(f"\nTriangulando {len(self.predictions)} muestras...")

        for i in range(len(self.predictions)):
            tri, _ = self.triangulate_sample(i)
            all_simplices.append(tri.simplices)
            all_neighbors.append(tri.neighbors)

            if (i + 1) % 100 == 0:
                print(f"  Procesadas: {i+1}/{len(self.predictions)}")

        # Guardar en formato comprimido
        np.savez_compressed(
            output_file,
            simplices=np.array(all_simplices, dtype=object),
            neighbors=np.array(all_neighbors, dtype=object),
            image_ids=self.image_ids,
            categories=self.categories,
            landmarks=self.predictions
        )

        # Estadísticas
        num_triangles = [len(s) for s in all_simplices]
        stats = {
            'total_samples': len(all_simplices),
            'avg_triangles': np.mean(num_triangles),
            'min_triangles': np.min(num_triangles),
            'max_triangles': np.max(num_triangles),
            'file_size_mb': Path(output_file).stat().st_size / (1024 * 1024)
        }

        print(f"\n✅ Exportación completa: {output_file}")
        print(f"   - Tamaño: {stats['file_size_mb']:.2f} MB")
        print(f"   - Triángulos/muestra: {stats['avg_triangles']:.1f} ± "
              f"{np.std(num_triangles):.1f} (rango: {stats['min_triangles']}-{stats['max_triangles']})")

        return stats


# EJEMPLO DE USO
if __name__ == "__main__":
    print("="*60)
    print("DELAUNAY TRIANGULATION - TEST")
    print("="*60)

    # Crear triangulador
    triangulator = LandmarkTriangulator()

    # Ejemplo 1: Triangular una muestra
    print("\n[1] Triangulando muestra 0...")
    tri, landmarks = triangulator.triangulate_sample(0)
    print(f"    ✓ Triángulos generados: {len(tri.simplices)}")
    print(f"    ✓ Landmarks: {landmarks.shape}")

    # Ejemplo 2: Visualizar triangulación básica
    print("\n[2] Generando visualización básica...")
    triangulator.visualize_triangulation(0, save_path='outputs/test_triangulation.png')

    # Ejemplo 3: Visualizar sobre imagen
    print("\n[3] Generando visualización sobre imagen real...")
    triangulator.visualize_on_image(0, save_path='outputs/test_overlay.png')

    # Ejemplo 4: Exportar todo
    print("\n[4] Exportando todas las triangulaciones...")
    stats = triangulator.export_all_triangulations('exports/triangulations_test.npz')

    print("\n" + "="*60)
    print("TEST COMPLETADO")
    print("="*60)

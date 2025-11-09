"""
Script de inferencia completo para predecir landmarks en todo el dataset

Este script:
1. Carga el modelo best (geometric_complete.pt)
2. Procesa todas las imágenes del dataset (train + val + test)
3. Calcula errores por landmark
4. Genera métricas geométricas completas
5. Retorna estructura de datos lista para exportación

Uso:
    python scripts/inference/predict_all.py
"""

import os
import sys
from pathlib import Path

# Agregar directorio raíz al path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.models.resnet_regressor import ResNetLandmarkRegressor
from src.data.dataset import LandmarkDataset, create_data_splits
from src.data.transforms import get_transforms
from src.models.geometric_utils import GeometricAnalyzer, compute_anatomical_consistency_score
from torch.utils.data import DataLoader


class CompleteLandmarkPredictor:
    """
    Predictor completo para landmarks con análisis geométrico
    """

    def __init__(self,
                 checkpoint_path: str,
                 annotations_file: str,
                 images_dir: str,
                 device: str = 'cuda',
                 batch_size: int = 16):
        """
        Args:
            checkpoint_path: Ruta al checkpoint del modelo
            annotations_file: Archivo CSV con anotaciones
            images_dir: Directorio raíz de imágenes
            device: Dispositivo de cómputo ('cuda' o 'cpu')
            batch_size: Tamaño del batch para inferencia
        """
        self.checkpoint_path = checkpoint_path
        self.annotations_file = annotations_file
        self.images_dir = images_dir
        self.device = device
        self.batch_size = batch_size

        # Inicializar analizador geométrico
        self.geometric_analyzer = GeometricAnalyzer(num_landmarks=15)

        # Cargar modelo
        print("=" * 80)
        print("CARGANDO MODELO BEST")
        print("=" * 80)
        self.model = self._load_model()

        # Cargar datos
        print("\n" + "=" * 80)
        print("PREPARANDO DATASET COMPLETO")
        print("=" * 80)
        self.full_dataset, self.splits_info = self._load_dataset()

    def _load_model(self) -> torch.nn.Module:
        """Cargar modelo desde checkpoint"""
        print(f"\nCargando checkpoint: {self.checkpoint_path}")

        # Crear modelo
        model = ResNetLandmarkRegressor(
            num_landmarks=15,
            pretrained=False,
            freeze_backbone=False,
            dropout_rate=0.5
        )

        # Cargar pesos
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Configurar para evaluación
        model.to(self.device)
        model.eval()

        # Mostrar información del checkpoint
        print(f"\nInformación del checkpoint:")
        print(f"  - Época: {checkpoint.get('epoch', 'N/A')}")
        print(f"  - Error pixel (validación): {checkpoint.get('best_pixel_error', 'N/A'):.2f}px")
        print(f"  - Val Loss: {checkpoint.get('val_loss', 'N/A')}")

        if 'loss_components' in checkpoint:
            print(f"  - Componentes del loss:")
            for component, value in checkpoint['loss_components'].items():
                print(f"      {component}: {value:.6f}")

        return model

    def _load_dataset(self) -> Tuple[LandmarkDataset, Dict]:
        """Cargar dataset completo con información de splits"""
        # Crear splits para identificar train/val/test
        train_indices, val_indices, test_indices = create_data_splits(
            self.annotations_file,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            random_seed=42
        )

        # Crear dataset completo (sin filtrar índices)
        transform = get_transforms(image_size=(224, 224), is_training=False)

        full_dataset = LandmarkDataset(
            annotations_file=self.annotations_file,
            images_dir=self.images_dir,
            transform=transform,
            indices=None  # Cargar TODAS las muestras
        )

        # Crear diccionario de splits para identificar cada muestra
        splits_info = {
            'train': set(train_indices),
            'val': set(val_indices),
            'test': set(test_indices)
        }

        print(f"\nDataset completo cargado:")
        print(f"  - Total de muestras: {len(full_dataset)}")
        print(f"  - Train: {len(train_indices)} muestras")
        print(f"  - Validation: {len(val_indices)} muestras")
        print(f"  - Test: {len(test_indices)} muestras")

        # Distribución por categoría
        category_dist = full_dataset.get_category_distribution()
        print(f"\n  - Distribución por categoría:")
        for category, count in category_dist.items():
            print(f"      {category}: {count} imágenes")

        return full_dataset, splits_info

    def _get_split_name(self, idx: int) -> str:
        """Determinar a qué split pertenece un índice"""
        for split_name, indices_set in self.splits_info.items():
            if idx in indices_set:
                return split_name
        return 'unknown'

    def predict_all(self) -> Dict:
        """
        Predecir landmarks para todo el dataset

        Returns:
            Diccionario con todas las predicciones y métricas
        """
        print("\n" + "=" * 80)
        print("GENERANDO PREDICCIONES PARA TODO EL DATASET")
        print("=" * 80)

        # Crear DataLoader
        dataloader = DataLoader(
            self.full_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if self.device == 'cuda' else False
        )

        # Contenedores para resultados
        all_predictions = []
        all_ground_truth = []
        all_metadata = []
        all_geometric_metrics = []

        print(f"\nProcesando {len(self.full_dataset)} imágenes en batches de {self.batch_size}...")

        with torch.no_grad():
            for batch_idx, (images, landmarks_gt, metadata_batch) in enumerate(tqdm(dataloader, desc="Prediciendo")):
                # Mover a device
                images = images.to(self.device)
                landmarks_gt = landmarks_gt.to(self.device)

                # Predicción
                landmarks_pred = self.model(images)

                # Calcular métricas geométricas
                geometric_metrics = self.geometric_analyzer.analyze_batch(landmarks_pred)

                # Calcular score de consistencia anatómica
                consistency_scores = compute_anatomical_consistency_score(landmarks_pred)

                # Mover a CPU y convertir a numpy
                landmarks_pred_np = landmarks_pred.cpu().numpy()
                landmarks_gt_np = landmarks_gt.cpu().numpy()

                # Almacenar resultados
                all_predictions.extend(landmarks_pred_np)
                all_ground_truth.extend(landmarks_gt_np)

                # Almacenar métricas geométricas y metadata por muestra
                batch_size_actual = images.size(0)
                for i in range(batch_size_actual):
                    # Convertir metadata del batch (dict de listas) a dict individual
                    meta_dict = {
                        'filename': metadata_batch['filename'][i],
                        'category': metadata_batch['category'][i],
                        'image_path': metadata_batch['image_path'][i]
                    }
                    all_metadata.append(meta_dict)

                    geometric_data = {
                        'symmetry_error_mean': geometric_metrics['symmetry_error_mean'][i].item(),
                        'bilateral_consistency': geometric_metrics['bilateral_consistency'][i].item(),
                        'anatomical_validity': geometric_metrics['anatomical_validity'][i].item(),
                        'consistency_score': consistency_scores[i].item(),
                        'thoracic_width': geometric_metrics['thoracic_width'][i].item(),
                        'thoracic_height': geometric_metrics['thoracic_height'][i].item(),
                        'thoracic_area': geometric_metrics['thoracic_area'][i].item(),
                        'cardiothoracic_ratio': geometric_metrics['cardiothoracic_ratio'][i].item(),
                        'compactness': geometric_metrics['compactness'][i].item(),
                        'aspect_ratio': geometric_metrics['aspect_ratio'][i].item(),
                    }

                    # Agregar distancias anatómicas
                    for dist_name in ['distance_mediastino_superior_inferior',
                                     'distance_eje_central_medio',
                                     'distance_ancho_toracico_superior',
                                     'distance_ancho_toracico_medio',
                                     'distance_ancho_toracico_inferior']:
                        if dist_name in geometric_metrics:
                            geometric_data[dist_name] = geometric_metrics[dist_name][i].item()

                    all_geometric_metrics.append(geometric_data)

        # Convertir a arrays numpy
        predictions_array = np.array(all_predictions)  # (N, 30)
        ground_truth_array = np.array(all_ground_truth)  # (N, 30)

        # Calcular errores
        print("\n" + "=" * 80)
        print("CALCULANDO ERRORES Y MÉTRICAS")
        print("=" * 80)

        errors_data = self._calculate_errors(predictions_array, ground_truth_array)

        # Preparar metadata enriquecida
        enriched_metadata = self._enrich_metadata(all_metadata, errors_data, all_geometric_metrics)

        # Construir resultado final
        results = {
            'predictions': predictions_array,
            'ground_truth': ground_truth_array,
            'metadata': enriched_metadata,
            'geometric_metrics': all_geometric_metrics,
            'summary': self._generate_summary(errors_data, enriched_metadata)
        }

        return results

    def _calculate_errors(self, predictions: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """
        Calcular errores detallados por landmark y por muestra

        Args:
            predictions: Array (N, 30)
            ground_truth: Array (N, 30)

        Returns:
            Diccionario con errores calculados
        """
        # Reshape a (N, 15, 2) para facilitar cálculos
        pred_reshaped = predictions.reshape(-1, 15, 2)
        gt_reshaped = ground_truth.reshape(-1, 15, 2)

        # Desnormalizar a píxeles (suponiendo imagen 224x224)
        pred_pixels = pred_reshaped * 224
        gt_pixels = gt_reshaped * 224

        # Error euclidiano por landmark
        errors_per_landmark = np.sqrt(np.sum((pred_pixels - gt_pixels) ** 2, axis=2))  # (N, 15)

        # Error promedio por muestra
        errors_per_sample = np.mean(errors_per_landmark, axis=1)  # (N,)

        # Estadísticas globales
        print(f"\nEstadísticas de error (en píxeles):")
        print(f"  - Error promedio: {np.mean(errors_per_sample):.2f}px")
        print(f"  - Mediana: {np.median(errors_per_sample):.2f}px")
        print(f"  - Desviación estándar: {np.std(errors_per_sample):.2f}px")
        print(f"  - Error mínimo: {np.min(errors_per_sample):.2f}px")
        print(f"  - Error máximo: {np.max(errors_per_sample):.2f}px")

        # Percentiles
        percentiles = [25, 50, 75, 90, 95, 99]
        print(f"\n  - Percentiles:")
        for p in percentiles:
            print(f"      P{p}: {np.percentile(errors_per_sample, p):.2f}px")

        # Clasificación de calidad
        excellent = np.sum(errors_per_sample < 5.0)
        very_good = np.sum((errors_per_sample >= 5.0) & (errors_per_sample < 8.5))
        good = np.sum((errors_per_sample >= 8.5) & (errors_per_sample < 15.0))
        review = np.sum(errors_per_sample >= 15.0)

        total = len(errors_per_sample)
        print(f"\n  - Distribución de calidad:")
        print(f"      Excelente (<5px):     {excellent:4d} ({excellent/total*100:5.1f}%)")
        print(f"      Muy bueno (5-8.5px):  {very_good:4d} ({very_good/total*100:5.1f}%)")
        print(f"      Bueno (8.5-15px):     {good:4d} ({good/total*100:5.1f}%)")
        print(f"      Revisar (≥15px):      {review:4d} ({review/total*100:5.1f}%)")

        return {
            'errors_per_landmark': errors_per_landmark,
            'errors_per_sample': errors_per_sample,
            'statistics': {
                'mean': float(np.mean(errors_per_sample)),
                'median': float(np.median(errors_per_sample)),
                'std': float(np.std(errors_per_sample)),
                'min': float(np.min(errors_per_sample)),
                'max': float(np.max(errors_per_sample)),
                'percentiles': {f'p{p}': float(np.percentile(errors_per_sample, p)) for p in percentiles}
            },
            'quality_distribution': {
                'excellent': int(excellent),
                'very_good': int(very_good),
                'good': int(good),
                'review': int(review)
            }
        }

    def _enrich_metadata(self, metadata_list: List[Dict],
                        errors_data: Dict,
                        geometric_metrics: List[Dict]) -> List[Dict]:
        """
        Enriquecer metadata con errores y métricas geométricas

        Args:
            metadata_list: Lista de diccionarios de metadata original
            errors_data: Diccionario con errores calculados
            geometric_metrics: Lista de métricas geométricas

        Returns:
            Lista de diccionarios de metadata enriquecida
        """
        enriched = []

        for idx, meta in enumerate(metadata_list):
            # Copiar metadata original
            enriched_meta = {
                'sample_id': idx,
                'filename': meta['filename'],
                'category': meta['category'],
                'image_path': meta['image_path'],
            }

            # Determinar split
            enriched_meta['split'] = self._get_split_name(idx)

            # Agregar errores
            enriched_meta['error_avg_px'] = float(errors_data['errors_per_sample'][idx])
            enriched_meta['errors_per_landmark'] = errors_data['errors_per_landmark'][idx].tolist()

            # Clasificación de calidad
            error = enriched_meta['error_avg_px']
            if error < 5.0:
                quality = 'excellent'
            elif error < 8.5:
                quality = 'very_good'
            elif error < 15.0:
                quality = 'good'
            else:
                quality = 'review'
            enriched_meta['quality_category'] = quality

            # Agregar métricas geométricas
            enriched_meta['geometric_metrics'] = geometric_metrics[idx]

            enriched.append(enriched_meta)

        return enriched

    def _generate_summary(self, errors_data: Dict, metadata: List[Dict]) -> Dict:
        """
        Generar resumen estadístico de los resultados

        Args:
            errors_data: Diccionario con errores
            metadata: Lista de metadata enriquecida

        Returns:
            Diccionario con resumen
        """
        # Agrupar por split
        splits = {}
        for meta in metadata:
            split = meta['split']
            if split not in splits:
                splits[split] = {'count': 0, 'errors': [], 'categories': {}}

            splits[split]['count'] += 1
            splits[split]['errors'].append(meta['error_avg_px'])

            category = meta['category']
            if category not in splits[split]['categories']:
                splits[split]['categories'][category] = {'count': 0, 'errors': []}
            splits[split]['categories'][category]['count'] += 1
            splits[split]['categories'][category]['errors'].append(meta['error_avg_px'])

        # Calcular estadísticas por split
        splits_summary = {}
        for split_name, split_data in splits.items():
            errors_array = np.array(split_data['errors'])
            splits_summary[split_name] = {
                'count': split_data['count'],
                'error_mean': float(np.mean(errors_array)),
                'error_median': float(np.median(errors_array)),
                'error_std': float(np.std(errors_array)),
                'categories': {}
            }

            # Estadísticas por categoría dentro del split
            for cat_name, cat_data in split_data['categories'].items():
                cat_errors = np.array(cat_data['errors'])
                splits_summary[split_name]['categories'][cat_name] = {
                    'count': cat_data['count'],
                    'error_mean': float(np.mean(cat_errors)),
                    'error_median': float(np.median(cat_errors))
                }

        summary = {
            'total_samples': len(metadata),
            'global_statistics': errors_data['statistics'],
            'quality_distribution': errors_data['quality_distribution'],
            'splits': splits_summary
        }

        return summary


def main():
    """Función principal"""
    # Configuración
    ROOT_DIR = Path(__file__).parent.parent.parent

    CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "geometric_complete.pt"
    ANNOTATIONS_FILE = ROOT_DIR / "data" / "coordenadas" / "coordenadas_maestro.csv"
    IMAGES_DIR = ROOT_DIR / "data" / "dataset"

    # Verificar archivos
    if not CHECKPOINT_PATH.exists():
        print(f"❌ Error: No se encuentra el checkpoint: {CHECKPOINT_PATH}")
        return

    if not ANNOTATIONS_FILE.exists():
        print(f"❌ Error: No se encuentra el archivo de anotaciones: {ANNOTATIONS_FILE}")
        return

    if not IMAGES_DIR.exists():
        print(f"❌ Error: No se encuentra el directorio de imágenes: {IMAGES_DIR}")
        return

    # Detectar device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Usando device: {device}")

    # Crear predictor
    predictor = CompleteLandmarkPredictor(
        checkpoint_path=str(CHECKPOINT_PATH),
        annotations_file=str(ANNOTATIONS_FILE),
        images_dir=str(IMAGES_DIR),
        device=device,
        batch_size=16
    )

    # Generar predicciones
    results = predictor.predict_all()

    # Guardar resultados en formato pickle temporal
    import pickle
    output_file = ROOT_DIR / "exports" / "predictions_complete.pkl"
    output_file.parent.mkdir(exist_ok=True, parents=True)

    with open(output_file, 'wb') as f:
        pickle.dump(results, f)

    print(f"\n" + "=" * 80)
    print("RESULTADOS GUARDADOS")
    print("=" * 80)
    print(f"Archivo: {output_file}")
    print(f"Tamaño: {output_file.stat().st_size / 1024 / 1024:.2f} MB")

    print("\n" + "=" * 80)
    print("RESUMEN FINAL")
    print("=" * 80)
    print(f"Total de predicciones: {results['summary']['total_samples']}")
    print(f"Error promedio global: {results['summary']['global_statistics']['mean']:.2f}px")
    print(f"\nPor split:")
    for split_name, split_data in results['summary']['splits'].items():
        print(f"  {split_name}: {split_data['count']} muestras, error={split_data['error_mean']:.2f}px")

    print("\n✅ Proceso completado exitosamente!")


if __name__ == "__main__":
    main()

"""
Script de exportación multi-formato para resultados de predicción de landmarks

Este script exporta las predicciones a múltiples formatos:
- CSV: Formato tabular compatible con Excel, pandas, R
- NPZ: Arrays NumPy comprimidos para procesamiento científico
- HDF5: Formato jerárquico para datasets grandes con metadata

Uso:
    python scripts/export/export_results.py
"""

import os
import sys
from pathlib import Path

# Agregar directorio raíz al path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import pickle
import h5py
from typing import Dict, List
import json


class LandmarkResultsExporter:
    """
    Exportador multi-formato para resultados de predicción de landmarks
    """

    def __init__(self, results_pickle_path: str, output_dir: str):
        """
        Args:
            results_pickle_path: Ruta al archivo pickle con resultados
            output_dir: Directorio de salida para exports
        """
        self.results_pickle_path = Path(results_pickle_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        print("=" * 80)
        print("EXPORTADOR DE RESULTADOS - MÚLTIPLES FORMATOS")
        print("=" * 80)

        # Cargar resultados
        print(f"\nCargando resultados desde: {self.results_pickle_path}")
        with open(self.results_pickle_path, 'rb') as f:
            self.results = pickle.load(f)

        print(f"✅ Resultados cargados: {self.results['summary']['total_samples']} muestras")

    def export_all(self):
        """Exportar a todos los formatos"""
        print("\n" + "=" * 80)
        print("INICIANDO EXPORTACIÓN MULTI-FORMATO")
        print("=" * 80)

        # 1. Exportar a CSV
        print("\n[1/3] Exportando a CSV...")
        csv_path = self.export_to_csv()
        print(f"✅ CSV generado: {csv_path}")
        print(f"   Tamaño: {csv_path.stat().st_size / 1024:.2f} KB")

        # 2. Exportar a NPZ
        print("\n[2/3] Exportando a NPZ (NumPy)...")
        npz_path = self.export_to_npz()
        print(f"✅ NPZ generado: {npz_path}")
        print(f"   Tamaño: {npz_path.stat().st_size / 1024:.2f} KB")

        # 3. Exportar a HDF5
        print("\n[3/3] Exportando a HDF5...")
        h5_path = self.export_to_hdf5()
        print(f"✅ HDF5 generado: {h5_path}")
        print(f"   Tamaño: {h5_path.stat().st_size / 1024:.2f} KB")

        # Guardar resumen en JSON
        print("\n[EXTRA] Guardando resumen en JSON...")
        summary_path = self.export_summary_json()
        print(f"✅ Resumen JSON: {summary_path}")

        print("\n" + "=" * 80)
        print("EXPORTACIÓN COMPLETADA")
        print("=" * 80)
        print(f"\nArchivos generados en: {self.output_dir}")
        print(f"  - {csv_path.name}")
        print(f"  - {npz_path.name}")
        print(f"  - {h5_path.name}")
        print(f"  - {summary_path.name}")

        return {
            'csv': csv_path,
            'npz': npz_path,
            'hdf5': h5_path,
            'summary': summary_path
        }

    def export_to_csv(self) -> Path:
        """
        Exportar a formato CSV

        Columnas:
        - Identificación: sample_id, filename, category, split
        - Coordenadas predichas: pred_x1, pred_y1, ..., pred_x15, pred_y15
        - Ground truth: gt_x1, gt_y1, ..., gt_x15, gt_y15
        - Errores: error_avg_px, error_landmark_1, ..., error_landmark_15
        - Calidad: quality_category
        - Métricas geométricas: todas las métricas calculadas
        """
        csv_path = self.output_dir / "landmarks_complete.csv"

        # Preparar datos
        rows = []

        predictions = self.results['predictions']
        ground_truth = self.results['ground_truth']
        metadata = self.results['metadata']

        for idx, meta in enumerate(metadata):
            row = {}

            # Identificación
            row['sample_id'] = meta['sample_id']
            row['filename'] = meta['filename']
            row['category'] = meta['category']
            row['split'] = meta['split']

            # Coordenadas predichas (normalizado)
            pred_coords = predictions[idx]  # 30 valores
            for i in range(15):
                row[f'pred_x{i+1}'] = pred_coords[i*2]
                row[f'pred_y{i+1}'] = pred_coords[i*2 + 1]

            # Coordenadas predichas en píxeles (224x224)
            for i in range(15):
                row[f'pred_x{i+1}_px'] = pred_coords[i*2] * 224
                row[f'pred_y{i+1}_px'] = pred_coords[i*2 + 1] * 224

            # Ground truth (normalizado)
            gt_coords = ground_truth[idx]  # 30 valores
            for i in range(15):
                row[f'gt_x{i+1}'] = gt_coords[i*2]
                row[f'gt_y{i+1}'] = gt_coords[i*2 + 1]

            # Ground truth en píxeles
            for i in range(15):
                row[f'gt_x{i+1}_px'] = gt_coords[i*2] * 224
                row[f'gt_y{i+1}_px'] = gt_coords[i*2 + 1] * 224

            # Errores
            row['error_avg_px'] = meta['error_avg_px']
            for i, error in enumerate(meta['errors_per_landmark']):
                row[f'error_landmark_{i+1}_px'] = error

            # Calidad
            row['quality_category'] = meta['quality_category']

            # Métricas geométricas
            geom = meta['geometric_metrics']
            row['symmetry_error_mean'] = geom['symmetry_error_mean']
            row['bilateral_consistency'] = geom['bilateral_consistency']
            row['anatomical_validity'] = geom['anatomical_validity']
            row['consistency_score'] = geom['consistency_score']
            row['thoracic_width'] = geom['thoracic_width']
            row['thoracic_height'] = geom['thoracic_height']
            row['thoracic_area'] = geom['thoracic_area']
            row['cardiothoracic_ratio'] = geom['cardiothoracic_ratio']
            row['compactness'] = geom['compactness']
            row['aspect_ratio'] = geom['aspect_ratio']

            # Distancias anatómicas
            for dist_key in ['distance_mediastino_superior_inferior',
                           'distance_eje_central_medio',
                           'distance_ancho_toracico_superior',
                           'distance_ancho_toracico_medio',
                           'distance_ancho_toracico_inferior']:
                if dist_key in geom:
                    row[dist_key] = geom[dist_key]

            rows.append(row)

        # Crear DataFrame y guardar
        df = pd.DataFrame(rows)

        # Reordenar columnas para mejor legibilidad
        id_cols = ['sample_id', 'filename', 'category', 'split']
        error_cols = ['error_avg_px', 'quality_category']
        geom_cols = [col for col in df.columns if col.startswith(('symmetry', 'bilateral', 'anatomical',
                                                                   'consistency', 'thoracic', 'cardio',
                                                                   'compactness', 'aspect', 'distance'))]
        error_landmark_cols = [col for col in df.columns if col.startswith('error_landmark')]
        pred_cols = [col for col in df.columns if col.startswith('pred_')]
        gt_cols = [col for col in df.columns if col.startswith('gt_')]

        ordered_cols = id_cols + error_cols + geom_cols + error_landmark_cols + pred_cols + gt_cols
        df = df[ordered_cols]

        df.to_csv(csv_path, index=False)

        print(f"   CSV shape: {df.shape} (filas × columnas)")

        return csv_path

    def export_to_npz(self) -> Path:
        """
        Exportar a formato NPZ (NumPy compressed)

        Arrays:
        - predictions: (N, 15, 2) coordenadas predichas normalizadas
        - predictions_pixels: (N, 15, 2) coordenadas predichas en píxeles
        - ground_truth: (N, 15, 2) coordenadas ground truth normalizadas
        - ground_truth_pixels: (N, 15, 2) coordenadas ground truth en píxeles
        - errors_per_landmark: (N, 15) error en píxeles por landmark
        - errors_per_sample: (N,) error promedio por muestra
        - image_ids: (N,) nombres de archivos
        - categories: (N,) categorías médicas
        - splits: (N,) split (train/val/test)
        - quality_categories: (N,) categoría de calidad
        - geometric_metrics: structured array con todas las métricas
        """
        npz_path = self.output_dir / "landmarks_complete.npz"

        # Preparar arrays
        N = len(self.results['metadata'])

        # Coordenadas reshape a (N, 15, 2)
        predictions = self.results['predictions'].reshape(N, 15, 2)
        ground_truth = self.results['ground_truth'].reshape(N, 15, 2)

        predictions_pixels = predictions * 224
        ground_truth_pixels = ground_truth * 224

        # Errores
        errors_per_landmark = np.array([meta['errors_per_landmark'] for meta in self.results['metadata']])
        errors_per_sample = np.array([meta['error_avg_px'] for meta in self.results['metadata']])

        # Metadata
        image_ids = np.array([meta['filename'] for meta in self.results['metadata']], dtype=object)
        categories = np.array([meta['category'] for meta in self.results['metadata']], dtype=object)
        splits = np.array([meta['split'] for meta in self.results['metadata']], dtype=object)
        quality_categories = np.array([meta['quality_category'] for meta in self.results['metadata']], dtype=object)

        # Métricas geométricas como structured array
        geom_dtype = [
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

        geometric_metrics = np.zeros(N, dtype=geom_dtype)
        for idx, meta in enumerate(self.results['metadata']):
            geom = meta['geometric_metrics']
            for field_name, _ in geom_dtype:
                geometric_metrics[idx][field_name] = geom.get(field_name, 0.0)

        # Guardar en NPZ comprimido
        np.savez_compressed(
            npz_path,
            predictions=predictions,
            predictions_pixels=predictions_pixels,
            ground_truth=ground_truth,
            ground_truth_pixels=ground_truth_pixels,
            errors_per_landmark=errors_per_landmark,
            errors_per_sample=errors_per_sample,
            image_ids=image_ids,
            categories=categories,
            splits=splits,
            quality_categories=quality_categories,
            geometric_metrics=geometric_metrics
        )

        print(f"   Arrays guardados:")
        print(f"      - predictions: {predictions.shape}")
        print(f"      - ground_truth: {ground_truth.shape}")
        print(f"      - errors_per_landmark: {errors_per_landmark.shape}")
        print(f"      - geometric_metrics: {geometric_metrics.shape}")

        return npz_path

    def export_to_hdf5(self) -> Path:
        """
        Exportar a formato HDF5 con estructura jerárquica

        Estructura:
        /predictions
            /coordinates (N, 15, 2)
            /coordinates_pixels (N, 15, 2)
        /ground_truth
            /coordinates (N, 15, 2)
            /coordinates_pixels (N, 15, 2)
        /errors
            /per_landmark (N, 15)
            /per_sample (N,)
        /metadata
            /image_ids (N,)
            /categories (N,)
            /splits (N,)
            /quality_categories (N,)
        /geometric_metrics
            /symmetry_error_mean (N,)
            /bilateral_consistency (N,)
            ... (todas las métricas)
        /summary
            (atributos con estadísticas globales)
        """
        h5_path = self.output_dir / "landmarks_complete.h5"

        N = len(self.results['metadata'])

        with h5py.File(h5_path, 'w') as f:
            # Grupo: predictions
            pred_group = f.create_group('predictions')
            predictions = self.results['predictions'].reshape(N, 15, 2)
            pred_group.create_dataset('coordinates', data=predictions, compression='gzip')
            pred_group.create_dataset('coordinates_pixels', data=predictions * 224, compression='gzip')

            # Grupo: ground_truth
            gt_group = f.create_group('ground_truth')
            ground_truth = self.results['ground_truth'].reshape(N, 15, 2)
            gt_group.create_dataset('coordinates', data=ground_truth, compression='gzip')
            gt_group.create_dataset('coordinates_pixels', data=ground_truth * 224, compression='gzip')

            # Grupo: errors
            errors_group = f.create_group('errors')
            errors_per_landmark = np.array([meta['errors_per_landmark'] for meta in self.results['metadata']])
            errors_per_sample = np.array([meta['error_avg_px'] for meta in self.results['metadata']])
            errors_group.create_dataset('per_landmark', data=errors_per_landmark, compression='gzip')
            errors_group.create_dataset('per_sample', data=errors_per_sample, compression='gzip')

            # Grupo: metadata
            meta_group = f.create_group('metadata')
            image_ids = [meta['filename'] for meta in self.results['metadata']]
            categories = [meta['category'] for meta in self.results['metadata']]
            splits = [meta['split'] for meta in self.results['metadata']]
            quality_cats = [meta['quality_category'] for meta in self.results['metadata']]

            # HDF5 requiere strings como bytes o tipo especial
            meta_group.create_dataset('image_ids', data=np.array(image_ids, dtype='S50'), compression='gzip')
            meta_group.create_dataset('categories', data=np.array(categories, dtype='S20'), compression='gzip')
            meta_group.create_dataset('splits', data=np.array(splits, dtype='S10'), compression='gzip')
            meta_group.create_dataset('quality_categories', data=np.array(quality_cats, dtype='S20'), compression='gzip')

            # Grupo: geometric_metrics
            geom_group = f.create_group('geometric_metrics')

            # Extraer todas las métricas geométricas
            geom_keys = [
                'symmetry_error_mean', 'bilateral_consistency', 'anatomical_validity',
                'consistency_score', 'thoracic_width', 'thoracic_height', 'thoracic_area',
                'cardiothoracic_ratio', 'compactness', 'aspect_ratio',
                'distance_mediastino_superior_inferior', 'distance_eje_central_medio',
                'distance_ancho_toracico_superior', 'distance_ancho_toracico_medio',
                'distance_ancho_toracico_inferior'
            ]

            for key in geom_keys:
                values = np.array([meta['geometric_metrics'].get(key, 0.0) for meta in self.results['metadata']])
                geom_group.create_dataset(key, data=values, compression='gzip')

            # Grupo: summary (como atributos)
            summary_group = f.create_group('summary')
            summary = self.results['summary']

            # Guardar estadísticas globales como atributos
            summary_group.attrs['total_samples'] = summary['total_samples']
            summary_group.attrs['error_mean'] = summary['global_statistics']['mean']
            summary_group.attrs['error_median'] = summary['global_statistics']['median']
            summary_group.attrs['error_std'] = summary['global_statistics']['std']
            summary_group.attrs['error_min'] = summary['global_statistics']['min']
            summary_group.attrs['error_max'] = summary['global_statistics']['max']

            # Distribución de calidad
            quality_group = summary_group.create_group('quality_distribution')
            for quality, count in summary['quality_distribution'].items():
                quality_group.attrs[quality] = count

            # Por splits
            splits_group = summary_group.create_group('splits')
            for split_name, split_data in summary['splits'].items():
                split_subgroup = splits_group.create_group(split_name)
                split_subgroup.attrs['count'] = split_data['count']
                split_subgroup.attrs['error_mean'] = split_data['error_mean']
                split_subgroup.attrs['error_median'] = split_data['error_median']
                split_subgroup.attrs['error_std'] = split_data['error_std']

            print(f"   Estructura HDF5 creada con {len(list(f.keys()))} grupos principales")

        return h5_path

    def export_summary_json(self) -> Path:
        """Exportar resumen en formato JSON"""
        json_path = self.output_dir / "summary.json"

        summary = self.results['summary']

        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)

        return json_path


def main():
    """Función principal"""
    ROOT_DIR = Path(__file__).parent.parent.parent

    # Rutas
    RESULTS_PICKLE = ROOT_DIR / "exports" / "predictions_complete.pkl"
    OUTPUT_DIR = ROOT_DIR / "exports"

    # Verificar que exista el pickle
    if not RESULTS_PICKLE.exists():
        print(f"❌ Error: No se encuentra el archivo de resultados: {RESULTS_PICKLE}")
        print(f"\nPrimero ejecuta: python scripts/inference/predict_all.py")
        return

    # Crear exporter
    exporter = LandmarkResultsExporter(
        results_pickle_path=str(RESULTS_PICKLE),
        output_dir=str(OUTPUT_DIR)
    )

    # Exportar a todos los formatos
    exported_files = exporter.export_all()

    print("\n" + "=" * 80)
    print("✅ EXPORTACIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 80)


if __name__ == "__main__":
    main()

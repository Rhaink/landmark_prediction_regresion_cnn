"""
Ejemplos de uso de los datos exportados de landmarks

Este archivo contiene ejemplos prácticos para cargar y trabajar con
las predicciones exportadas en diferentes formatos.
"""

import numpy as np
import pandas as pd
import h5py


# ==============================================================================
# EJEMPLO 1: Cargar y analizar CSV con pandas
# ==============================================================================
def example_csv_pandas():
    """Ejemplo de carga y análisis de CSV con pandas"""
    print("=" * 80)
    print("EJEMPLO 1: CSV con pandas")
    print("=" * 80)

    # Cargar CSV
    df = pd.read_csv('landmarks_complete.csv')

    print(f"\nDataset shape: {df.shape}")
    print(f"Columnas: {df.columns.tolist()[:10]}...")  # Primeras 10 columnas

    # Filtrar por categoría
    covid_data = df[df['category'] == 'COVID']
    print(f"\nMuestras COVID-19: {len(covid_data)}")
    print(f"Error promedio COVID: {covid_data['error_avg_px'].mean():.2f}px")

    # Filtrar por calidad
    excellent = df[df['quality_category'] == 'excellent']
    print(f"\nPredicciones excelentes: {len(excellent)} ({len(excellent)/len(df)*100:.1f}%)")

    # Estadísticas por split
    print("\nEstadísticas por split:")
    print(df.groupby('split')['error_avg_px'].describe())

    # Extraer coordenadas predichas de una muestra
    sample = df.iloc[0]
    coords_pred = []
    for i in range(1, 16):
        x = sample[f'pred_x{i}_px']
        y = sample[f'pred_y{i}_px']
        coords_pred.append([x, y])

    coords_pred = np.array(coords_pred)  # Shape: (15, 2)
    print(f"\nCoordenadas predichas (muestra 0):")
    print(f"Shape: {coords_pred.shape}")
    print(f"Primeros 3 landmarks:\n{coords_pred[:3]}")


# ==============================================================================
# EJEMPLO 2: Cargar arrays NumPy comprimidos
# ==============================================================================
def example_numpy_npz():
    """Ejemplo de carga y procesamiento con NumPy"""
    print("\n" + "=" * 80)
    print("EJEMPLO 2: NPZ con NumPy")
    print("=" * 80)

    # Cargar datos
    data = np.load('landmarks_complete.npz', allow_pickle=True)

    print(f"\nArrays disponibles: {data.files}")

    # Coordenadas predichas
    predictions = data['predictions_pixels']  # (N, 15, 2)
    print(f"\nPredicciones shape: {predictions.shape}")
    print(f"Tipo de dato: {predictions.dtype}")

    # Ground truth
    ground_truth = data['ground_truth_pixels']
    print(f"Ground truth shape: {ground_truth.shape}")

    # Calcular error para una muestra específica
    sample_idx = 0
    pred = predictions[sample_idx]
    gt = ground_truth[sample_idx]
    errors = np.sqrt(np.sum((pred - gt) ** 2, axis=1))  # Error por landmark

    print(f"\nMuestra {sample_idx}:")
    print(f"  Error por landmark: {errors}")
    print(f"  Error promedio: {errors.mean():.2f}px")
    print(f"  Error máximo: {errors.max():.2f}px")

    # Métricas geométricas
    geom = data['geometric_metrics']
    print(f"\nMétricas geométricas (muestra {sample_idx}):")
    print(f"  Simetría: {geom[sample_idx]['symmetry_error_mean']:.4f}")
    print(f"  Consistencia bilateral: {geom[sample_idx]['bilateral_consistency']:.4f}")
    print(f"  Validez anatómica: {geom[sample_idx]['anatomical_validity']:.4f}")

    # Filtrar solo test set
    splits = data['splits']
    test_mask = splits == b'test'
    test_predictions = predictions[test_mask]
    test_errors = data['errors_per_sample'][test_mask]

    print(f"\nTest set:")
    print(f"  Muestras: {test_predictions.shape[0]}")
    print(f"  Error promedio: {test_errors.mean():.2f}px")

    data.close()


# ==============================================================================
# EJEMPLO 3: Cargar datos jerárquicos con HDF5
# ==============================================================================
def example_hdf5():
    """Ejemplo de carga y navegación de HDF5"""
    print("\n" + "=" * 80)
    print("EJEMPLO 3: HDF5")
    print("=" * 80)

    with h5py.File('landmarks_complete.h5', 'r') as f:
        print(f"\nGrupos principales: {list(f.keys())}")

        # Cargar predicciones
        predictions = f['predictions/coordinates_pixels'][:]
        print(f"\nPredicciones shape: {predictions.shape}")

        # Cargar errores
        errors = f['errors/per_sample'][:]
        print(f"Errores shape: {errors.shape}")

        # Metadata
        image_ids = f['metadata/image_ids'][:].astype(str)
        categories = f['metadata/categories'][:].astype(str)

        print(f"\nPrimeras 5 imágenes:")
        for i in range(5):
            print(f"  {image_ids[i]}: {categories[i]}, error={errors[i]:.2f}px")

        # Métricas geométricas individuales
        symmetry = f['geometric_metrics/symmetry_error_mean'][:]
        consistency = f['geometric_metrics/bilateral_consistency'][:]

        print(f"\nMétricas geométricas (promedio):")
        print(f"  Simetría: {symmetry.mean():.4f}")
        print(f"  Consistencia: {consistency.mean():.4f}")

        # Resumen global (atributos)
        print(f"\nResumen global:")
        print(f"  Total muestras: {f['summary'].attrs['total_samples']}")
        print(f"  Error promedio: {f['summary'].attrs['error_mean']:.2f}px")
        print(f"  Mediana: {f['summary'].attrs['error_median']:.2f}px")


# ==============================================================================
# EJEMPLO 4: Preparar datos para Delaunay Triangulation
# ==============================================================================
def example_delaunay_prep():
    """Ejemplo de preparación para triangulación de Delaunay"""
    print("\n" + "=" * 80)
    print("EJEMPLO 4: Preparación para Delaunay Triangulation")
    print("=" * 80)

    # Cargar coordenadas
    data = np.load('landmarks_complete.npz')
    predictions_px = data['predictions_pixels']  # (N, 15, 2)

    # Seleccionar una imagen (por ejemplo, la primera del test set)
    splits = data['splits']
    test_indices = np.where(splits == b'test')[0]

    sample_idx = test_indices[0]
    landmarks = predictions_px[sample_idx]  # (15, 2)

    print(f"\nMuestra seleccionada: {sample_idx}")
    print(f"Landmarks shape: {landmarks.shape}")
    print(f"Coordenadas:\n{landmarks}")

    # Verificar que las coordenadas estén en rango válido
    print(f"\nRango de coordenadas:")
    print(f"  X: [{landmarks[:, 0].min():.1f}, {landmarks[:, 0].max():.1f}]")
    print(f"  Y: [{landmarks[:, 1].min():.1f}, {landmarks[:, 1].max():.1f}]")

    # Las coordenadas están listas para usar con scipy.spatial.Delaunay
    print("\n✅ Coordenadas listas para Delaunay triangulation")
    print("Uso: from scipy.spatial import Delaunay")
    print("     tri = Delaunay(landmarks)")

    data.close()


# ==============================================================================
# EJEMPLO 5: Filtrar predicciones de alta calidad
# ==============================================================================
def example_filter_high_quality():
    """Ejemplo de filtrado de predicciones de alta calidad"""
    print("\n" + "=" * 80)
    print("EJEMPLO 5: Filtrar alta calidad para experimentos futuros")
    print("=" * 80)

    df = pd.read_csv('landmarks_complete.csv')

    # Filtrar solo predicciones excelentes (<5px)
    high_quality = df[df['error_avg_px'] < 5.0]

    print(f"\nPredicciones de alta calidad: {len(high_quality)}/{len(df)}")
    print(f"Porcentaje: {len(high_quality)/len(df)*100:.1f}%")

    # Distribución por categoría
    print("\nDistribución por categoría:")
    print(high_quality['category'].value_counts())

    # Distribución por split
    print("\nDistribución por split:")
    print(high_quality['split'].value_counts())

    # Extraer solo las coordenadas para procesamiento posterior
    coords_columns = [f'pred_x{i}_px' for i in range(1, 16)] + \
                     [f'pred_y{i}_px' for i in range(1, 16)]

    high_quality_coords = high_quality[coords_columns].values
    print(f"\nCoordenas extraídas shape: {high_quality_coords.shape}")

    # Guardar subset de alta calidad
    high_quality.to_csv('landmarks_high_quality.csv', index=False)
    print("✅ Guardado en: landmarks_high_quality.csv")


# ==============================================================================
# EJEMPLO 6: Análisis de simetría bilateral
# ==============================================================================
def example_symmetry_analysis():
    """Ejemplo de análisis de simetría bilateral"""
    print("\n" + "=" * 80)
    print("EJEMPLO 6: Análisis de simetría bilateral")
    print("=" * 80)

    data = np.load('landmarks_complete.npz', allow_pickle=True)
    predictions_px = data['predictions_pixels']

    # Pares simétricos (índices de landmarks)
    SYMMETRIC_PAIRS = [
        (2, 3),   # Ápices pulmonares (izq-der)
        (4, 5),   # Hilios (izq-der)
        (6, 7),   # Bases pulmonares (izq-der)
        (11, 12), # Bordes costales superiores
        (13, 14)  # Senos costofrénicos
    ]

    # Analizar primera muestra
    sample_idx = 0
    landmarks = predictions_px[sample_idx]

    print(f"\nAnálisis de simetría (muestra {sample_idx}):")

    for left_idx, right_idx in SYMMETRIC_PAIRS:
        left_point = landmarks[left_idx]
        right_point = landmarks[right_idx]

        # Calcular punto medio
        midpoint = (left_point + right_point) / 2

        # Distancia horizontal entre puntos simétricos
        horizontal_dist = abs(left_point[0] - right_point[0])

        # Diferencia vertical (debería ser pequeña para landmarks simétricos)
        vertical_diff = abs(left_point[1] - right_point[1])

        print(f"  Par landmarks ({left_idx+1:2d}, {right_idx+1:2d}):")
        print(f"    Distancia horizontal: {horizontal_dist:6.2f}px")
        print(f"    Diferencia vertical:  {vertical_diff:6.2f}px")
        print(f"    Punto medio: ({midpoint[0]:6.2f}, {midpoint[1]:6.2f})")

    data.close()


# ==============================================================================
# EJEMPLO 7: Cargar resumen estadístico JSON
# ==============================================================================
def example_summary_json():
    """Ejemplo de carga de resumen JSON"""
    print("\n" + "=" * 80)
    print("EJEMPLO 7: Resumen estadístico JSON")
    print("=" * 80)

    import json

    with open('summary.json', 'r') as f:
        summary = json.load(f)

    print(f"\nTotal de muestras: {summary['total_samples']}")

    print("\nEstadísticas globales:")
    stats = summary['global_statistics']
    print(f"  Error promedio: {stats['mean']:.2f}px")
    print(f"  Mediana: {stats['median']:.2f}px")
    print(f"  Desv. estándar: {stats['std']:.2f}px")
    print(f"  Rango: [{stats['min']:.2f}, {stats['max']:.2f}]px")

    print("\nDistribución de calidad:")
    quality = summary['quality_distribution']
    total = summary['total_samples']
    for category, count in quality.items():
        print(f"  {category:12s}: {count:4d} ({count/total*100:5.1f}%)")

    print("\nPor split:")
    for split_name, split_data in summary['splits'].items():
        print(f"  {split_name:5s}: {split_data['count']:3d} muestras, "
              f"error={split_data['error_mean']:5.2f}px")


# ==============================================================================
# MAIN - Ejecutar todos los ejemplos
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("EJEMPLOS DE USO - LANDMARKS EXPORTADOS")
    print("=" * 80)

    try:
        example_csv_pandas()
    except Exception as e:
        print(f"Error en ejemplo CSV: {e}")

    try:
        example_numpy_npz()
    except Exception as e:
        print(f"Error en ejemplo NPZ: {e}")

    try:
        example_hdf5()
    except Exception as e:
        print(f"Error en ejemplo HDF5: {e}")

    try:
        example_delaunay_prep()
    except Exception as e:
        print(f"Error en ejemplo Delaunay: {e}")

    try:
        example_filter_high_quality()
    except Exception as e:
        print(f"Error en ejemplo filtrado: {e}")

    try:
        example_symmetry_analysis()
    except Exception as e:
        print(f"Error en ejemplo simetría: {e}")

    try:
        example_summary_json()
    except Exception as e:
        print(f"Error en ejemplo JSON: {e}")

    print("\n" + "=" * 80)
    print("✅ TODOS LOS EJEMPLOS COMPLETADOS")
    print("=" * 80)

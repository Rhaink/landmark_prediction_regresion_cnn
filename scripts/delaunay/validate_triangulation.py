"""
Validation Functions for Delaunay Triangulations

This module provides comprehensive validation and reporting for
triangulated lung landmarks.
"""

import numpy as np
import json
from pathlib import Path
from collections import defaultdict


def validate_triangulation(tri, landmarks, min_area=1e-6):
    """
    Validar triangulación de Delaunay

    Verifica que la triangulación sea válida y no contenga triángulos
    degenerados (área cercana a cero).

    Args:
        tri: Objeto scipy.spatial.Delaunay
        landmarks: Coordenadas (15, 2) en píxeles
        min_area: Área mínima para considerar triángulo válido

    Returns:
        is_valid: bool, True si triangulación es válida
        stats: dict con estadísticas detalladas
    """
    stats = {
        'num_points': len(landmarks),
        'num_triangles': len(tri.simplices),
        'degenerate_triangles': 0,
        'triangle_areas': [],
        'min_area': float('inf'),
        'max_area': 0,
        'mean_area': 0
    }

    # Analizar cada triángulo
    for simplex in tri.simplices:
        pts = landmarks[simplex]

        # Calcular área usando fórmula de determinante
        # Área = 0.5 * |det([[x1, y1, 1], [x2, y2, 1], [x3, y3, 1]])|
        area = 0.5 * abs(
            pts[0, 0] * (pts[1, 1] - pts[2, 1]) +
            pts[1, 0] * (pts[2, 1] - pts[0, 1]) +
            pts[2, 0] * (pts[0, 1] - pts[1, 1])
        )

        stats['triangle_areas'].append(area)

        # Actualizar estadísticas
        stats['min_area'] = min(stats['min_area'], area)
        stats['max_area'] = max(stats['max_area'], area)

        # Detectar triángulos degenerados
        if area < min_area:
            stats['degenerate_triangles'] += 1

    # Calcular área promedio
    if stats['triangle_areas']:
        stats['mean_area'] = np.mean(stats['triangle_areas'])
        stats['std_area'] = np.std(stats['triangle_areas'])

    # Validación
    stats['is_valid'] = stats['degenerate_triangles'] == 0

    return stats['is_valid'], stats


def generate_validation_report(triangulator, output_file='outputs/delaunay_validation_report.txt',
                               json_file='outputs/delaunay_validation_report.json'):
    """
    Generar reporte completo de validación para todas las triangulaciones

    Args:
        triangulator: Instancia de LandmarkTriangulator
        output_file: Archivo de salida para reporte de texto
        json_file: Archivo de salida para reporte JSON

    Returns:
        report_data: dict con todos los datos del reporte
    """
    print("\n" + "="*70)
    print("VALIDACIÓN DE TRIANGULACIONES DELAUNAY")
    print("="*70)

    # Estructuras para almacenar resultados
    report_data = {
        'total_samples': len(triangulator.predictions),
        'categories': {},
        'overall_stats': {},
        'validation_summary': {},
        'per_sample_stats': []
    }

    # Contadores globales
    total_triangles = 0
    total_degenerate = 0
    all_triangle_counts = []
    all_areas = []

    # Estadísticas por categoría
    category_stats = defaultdict(lambda: {
        'count': 0,
        'total_triangles': 0,
        'degenerate_count': 0,
        'triangle_areas': []
    })

    # Validar cada muestra
    print(f"\nValidando {len(triangulator.predictions)} muestras...")

    for i in range(len(triangulator.predictions)):
        tri, landmarks = triangulator.triangulate_sample(i)
        is_valid, stats = validate_triangulation(tri, landmarks)

        # Obtener información de la muestra
        image_id = triangulator.image_ids[i]
        category = triangulator.categories[i]

        # Actualizar estadísticas globales
        total_triangles += stats['num_triangles']
        total_degenerate += stats['degenerate_triangles']
        all_triangle_counts.append(stats['num_triangles'])
        all_areas.extend(stats['triangle_areas'])

        # Actualizar estadísticas por categoría
        cat_stats = category_stats[category]
        cat_stats['count'] += 1
        cat_stats['total_triangles'] += stats['num_triangles']
        cat_stats['degenerate_count'] += stats['degenerate_triangles']
        cat_stats['triangle_areas'].extend(stats['triangle_areas'])

        # Guardar estadísticas de esta muestra
        report_data['per_sample_stats'].append({
            'sample_id': i,
            'image_id': image_id,
            'category': category,
            'num_triangles': stats['num_triangles'],
            'degenerate_triangles': stats['degenerate_triangles'],
            'mean_area': stats['mean_area'],
            'is_valid': is_valid
        })

        # Reportar muestras con problemas
        if not is_valid:
            print(f"  ⚠ Muestra {i} ({image_id}): {stats['degenerate_triangles']} triángulos degenerados")

        # Progreso
        if (i + 1) % 100 == 0:
            print(f"  Validadas: {i+1}/{len(triangulator.predictions)}")

    # Calcular estadísticas globales
    report_data['overall_stats'] = {
        'total_triangles': total_triangles,
        'avg_triangles_per_sample': np.mean(all_triangle_counts),
        'std_triangles_per_sample': np.std(all_triangle_counts),
        'min_triangles': np.min(all_triangle_counts),
        'max_triangles': np.max(all_triangle_counts),
        'total_degenerate': total_degenerate,
        'degenerate_percentage': (total_degenerate / total_triangles * 100) if total_triangles > 0 else 0,
        'mean_triangle_area': np.mean(all_areas),
        'std_triangle_area': np.std(all_areas),
        'min_triangle_area': np.min(all_areas),
        'max_triangle_area': np.max(all_areas)
    }

    # Calcular estadísticas por categoría
    for category, stats in category_stats.items():
        report_data['categories'][category] = {
            'sample_count': stats['count'],
            'total_triangles': stats['total_triangles'],
            'avg_triangles': stats['total_triangles'] / stats['count'],
            'degenerate_count': stats['degenerate_count'],
            'degenerate_percentage': (stats['degenerate_count'] / stats['total_triangles'] * 100)
                                    if stats['total_triangles'] > 0 else 0,
            'mean_area': np.mean(stats['triangle_areas']),
            'std_area': np.std(stats['triangle_areas'])
        }

    # Resumen de validación
    valid_samples = sum(1 for s in report_data['per_sample_stats'] if s['is_valid'])
    report_data['validation_summary'] = {
        'valid_samples': valid_samples,
        'invalid_samples': len(triangulator.predictions) - valid_samples,
        'validation_rate': (valid_samples / len(triangulator.predictions) * 100)
    }

    # Generar reporte de texto
    _write_text_report(report_data, output_file)

    # Guardar reporte JSON (convertir numpy types a Python types)
    report_data_serializable = _convert_numpy_types(report_data)
    with open(json_file, 'w') as f:
        json.dump(report_data_serializable, f, indent=2)

    print(f"\n✅ Reportes guardados:")
    print(f"   - Texto: {output_file}")
    print(f"   - JSON:  {json_file}")

    return report_data


def _convert_numpy_types(obj):
    """
    Convertir recursivamente tipos numpy a tipos nativos de Python para JSON

    Args:
        obj: Objeto a convertir (puede ser dict, list, numpy type, etc.)

    Returns:
        Objeto con tipos nativos de Python
    """
    if isinstance(obj, dict):
        return {key: _convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def _write_text_report(report_data, output_file):
    """
    Escribir reporte de validación en formato texto

    Args:
        report_data: dict con datos del reporte
        output_file: Ruta del archivo de salida
    """
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("REPORTE DE VALIDACIÓN - TRIANGULACIÓN DELAUNAY\n")
        f.write("="*70 + "\n\n")

        # Resumen general
        f.write("RESUMEN GENERAL\n")
        f.write("-"*70 + "\n")
        f.write(f"Total de muestras:           {report_data['total_samples']}\n")
        f.write(f"Muestras válidas:            {report_data['validation_summary']['valid_samples']}\n")
        f.write(f"Muestras inválidas:          {report_data['validation_summary']['invalid_samples']}\n")
        f.write(f"Tasa de validación:          {report_data['validation_summary']['validation_rate']:.2f}%\n")
        f.write("\n")

        # Estadísticas globales
        overall = report_data['overall_stats']
        f.write("ESTADÍSTICAS GLOBALES\n")
        f.write("-"*70 + "\n")
        f.write(f"Total de triángulos:         {overall['total_triangles']}\n")
        f.write(f"Triángulos por muestra:      {overall['avg_triangles_per_sample']:.2f} ± "
                f"{overall['std_triangles_per_sample']:.2f}\n")
        f.write(f"Rango triángulos/muestra:    [{overall['min_triangles']}, {overall['max_triangles']}]\n")
        f.write(f"Triángulos degenerados:      {overall['total_degenerate']} "
                f"({overall['degenerate_percentage']:.4f}%)\n")
        f.write(f"\nÁrea de triángulos (px²):\n")
        f.write(f"  Promedio:                  {overall['mean_triangle_area']:.2f} ± "
                f"{overall['std_triangle_area']:.2f}\n")
        f.write(f"  Rango:                     [{overall['min_triangle_area']:.2f}, "
                f"{overall['max_triangle_area']:.2f}]\n")
        f.write("\n")

        # Estadísticas por categoría
        f.write("ESTADÍSTICAS POR CATEGORÍA\n")
        f.write("-"*70 + "\n")

        for category, stats in sorted(report_data['categories'].items()):
            f.write(f"\n{category}:\n")
            f.write(f"  Muestras:                  {stats['sample_count']}\n")
            f.write(f"  Total triángulos:          {stats['total_triangles']}\n")
            f.write(f"  Triángulos/muestra:        {stats['avg_triangles']:.2f}\n")
            f.write(f"  Triángulos degenerados:    {stats['degenerate_count']} "
                    f"({stats['degenerate_percentage']:.4f}%)\n")
            f.write(f"  Área promedio (px²):       {stats['mean_area']:.2f} ± {stats['std_area']:.2f}\n")

        f.write("\n" + "="*70 + "\n")

        # Muestras con problemas
        invalid_samples = [s for s in report_data['per_sample_stats'] if not s['is_valid']]
        if invalid_samples:
            f.write("\nMUESTRAS CON TRIÁNGULOS DEGENERADOS\n")
            f.write("-"*70 + "\n")
            for sample in invalid_samples:
                f.write(f"  [{sample['sample_id']}] {sample['image_id']} ({sample['category']}): "
                       f"{sample['degenerate_triangles']} degenerados\n")
            f.write("\n")
        else:
            f.write("\n✓ Todas las muestras tienen triangulaciones válidas\n\n")

        f.write("="*70 + "\n")
        f.write("FIN DEL REPORTE\n")
        f.write("="*70 + "\n")


# EJEMPLO DE USO
if __name__ == "__main__":
    from triangulate import LandmarkTriangulator

    print("="*70)
    print("VALIDACIÓN DE TRIANGULACIONES - TEST")
    print("="*70)

    # Crear triangulador
    triangulator = LandmarkTriangulator()

    # Generar reporte de validación
    report = generate_validation_report(triangulator)

    print("\n" + "="*70)
    print("VALIDACIÓN COMPLETADA")
    print("="*70)

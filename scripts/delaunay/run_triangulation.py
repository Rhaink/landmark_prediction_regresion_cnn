#!/usr/bin/env python3
"""
Run Complete Delaunay Triangulation Pipeline

This script orchestrates the complete Delaunay triangulation workflow:
1. Load predicted landmarks from NPZ
2. Triangulate all samples using Delaunay algorithm
3. Validate triangulations (detect degenerate triangles)
4. Generate comprehensive validation report
5. Export triangulations to NPZ for Phase 2 (Warping)

Usage:
    python scripts/delaunay/run_triangulation.py
"""

import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.delaunay.triangulate import LandmarkTriangulator
from scripts.delaunay.validate_triangulation import generate_validation_report


def main():
    """Run complete triangulation pipeline"""

    print("="*70)
    print("DELAUNAY TRIANGULATION PIPELINE")
    print("="*70)
    print()

    start_time = time.time()

    # -------------------------------------------------------------------------
    # PASO 1: Cargar datos
    # -------------------------------------------------------------------------
    print("[PASO 1/4] Cargando datos de landmarks...")
    print("-"*70)

    try:
        triangulator = LandmarkTriangulator(
            landmarks_file='exports/landmarks_complete.npz'
        )
        print(f"✓ Datos cargados exitosamente\n")
    except FileNotFoundError as e:
        print(f"❌ Error: Archivo no encontrado")
        print(f"   {e}")
        print("\n💡 Sugerencia: Verifica que exports/landmarks_complete.npz existe")
        return 1
    except Exception as e:
        print(f"❌ Error al cargar datos: {e}")
        return 1

    # -------------------------------------------------------------------------
    # PASO 2: Triangular todas las muestras
    # -------------------------------------------------------------------------
    print("[PASO 2/4] Triangulando todas las muestras...")
    print("-"*70)

    try:
        stats = triangulator.export_all_triangulations(
            output_file='exports/triangulations.npz'
        )
        print(f"✓ Triangulación completada\n")
    except Exception as e:
        print(f"❌ Error durante triangulación: {e}")
        return 1

    # -------------------------------------------------------------------------
    # PASO 3: Validar triangulaciones
    # -------------------------------------------------------------------------
    print("[PASO 3/4] Validando triangulaciones...")
    print("-"*70)

    try:
        report = generate_validation_report(
            triangulator,
            output_file='outputs/delaunay_validation_report.txt',
            json_file='outputs/delaunay_validation_report.json'
        )
        print(f"✓ Validación completada\n")
    except Exception as e:
        print(f"❌ Error durante validación: {e}")
        return 1

    # -------------------------------------------------------------------------
    # PASO 4: Resumen final
    # -------------------------------------------------------------------------
    print("[PASO 4/4] Generando resumen final...")
    print("-"*70)

    elapsed_time = time.time() - start_time

    # Mostrar resumen
    print()
    print("="*70)
    print("RESUMEN DE EJECUCIÓN")
    print("="*70)
    print()

    print("📊 ESTADÍSTICAS GENERALES:")
    print(f"  • Muestras procesadas:       {report['total_samples']}")
    print(f"  • Total de triángulos:       {report['overall_stats']['total_triangles']}")
    print(f"  • Triángulos/muestra:        {report['overall_stats']['avg_triangles_per_sample']:.2f} ± "
          f"{report['overall_stats']['std_triangles_per_sample']:.2f}")
    print()

    print("✅ VALIDACIÓN:")
    print(f"  • Muestras válidas:          {report['validation_summary']['valid_samples']} "
          f"({report['validation_summary']['validation_rate']:.2f}%)")
    print(f"  • Muestras con problemas:    {report['validation_summary']['invalid_samples']}")
    print(f"  • Triángulos degenerados:    {report['overall_stats']['total_degenerate']} "
          f"({report['overall_stats']['degenerate_percentage']:.4f}%)")
    print()

    print("📁 ARCHIVOS GENERADOS:")
    print(f"  • exports/triangulations.npz")
    print(f"    Tamaño: {stats['file_size_mb']:.2f} MB")
    print(f"  • outputs/delaunay_validation_report.txt")
    print(f"  • outputs/delaunay_validation_report.json")
    print()

    print("📈 ESTADÍSTICAS POR CATEGORÍA:")
    for category, cat_stats in sorted(report['categories'].items()):
        print(f"  • {category}:")
        print(f"    - Muestras: {cat_stats['sample_count']}")
        print(f"    - Triángulos/muestra: {cat_stats['avg_triangles']:.2f}")
        print(f"    - Degenerados: {cat_stats['degenerate_count']} "
              f"({cat_stats['degenerate_percentage']:.4f}%)")

    print()
    print(f"⏱  Tiempo total de ejecución: {elapsed_time:.2f} segundos")
    print()

    # Verificar si hay problemas graves
    if report['validation_summary']['validation_rate'] < 95:
        print("⚠  ADVERTENCIA: Más del 5% de las muestras tienen triángulos degenerados")
        print("   Revisa outputs/delaunay_validation_report.txt para detalles")
        print()

    print("="*70)
    print("✅ FASE 1 (DELAUNAY TRIANGULATION) COMPLETADA")
    print("="*70)
    print()
    print("🎯 PRÓXIMOS PASOS:")
    print("   1. Revisar reporte de validación en outputs/")
    print("   2. Verificar algunas visualizaciones con:")
    print("      python -c \"from scripts.delaunay import LandmarkTriangulator; \\")
    print("                 t = LandmarkTriangulator(); \\")
    print("                 t.visualize_on_image(0, save_path='outputs/sample_0.png')\"")
    print("   3. Proceder a Fase 2: Warping geométrico")
    print()

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

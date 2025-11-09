# Documentación de Tesis - Sistema de Predicción de Landmarks Anatómicos

Este directorio contiene la documentación completa en LaTeX para la defensa de tesis del sistema de predicción de landmarks anatómicos pulmonares mediante redes neuronales convolucionales profundas.

## Estructura de Documentos

### Documentos Principales

1. **`tesis_principal.tex`** - Documento maestro de tesis
   - Integra todos los capítulos
   - Incluye portada, resumen, índices
   - Compilar este archivo genera la tesis completa

2. **`01_fundamentos_matematicos.tex`** - Capítulo 1
   - Teoría de optimización
   - Funciones de pérdida (Wing Loss, Symmetry Loss, Distance Loss)
   - Geometría computacional (Delaunay triangulation)
   - Teoría de regularización
   - Análisis de convergencia

3. **`02_arquitectura_modelo.tex`** - Capítulo 2
   - Arquitectura detallada de ResNet-18
   - Coordinate Attention Module
   - Regression Head
   - Decisiones de diseño arquitectónico
   - Análisis de parámetros y complejidad

4. **`03_metodologia_experimental.tex`** - Capítulo 3
   - Descripción del dataset (957 muestras)
   - Pipeline de preprocesamiento
   - Data augmentation
   - Protocolo de entrenamiento por fases
   - Métricas de evaluación
   - Configuración de hiperparámetros

5. **`04_resultados_analisis.tex`** - Capítulo 4
   - Resultados globales del sistema
   - Evolución por fases
   - Análisis por landmark individual
   - Estudios de ablación
   - Comparación con estado del arte
   - Análisis de casos extremos
   - Validación clínica

6. **`bibliografia.bib`** - Referencias bibliográficas
   - 45+ referencias científicas
   - Papers de Deep Learning, CV médica, geometría computacional
   - Formato BibTeX compatible con biblatex

## Cómo Compilar

### Requisitos Previos

Necesitas tener instalado un sistema LaTeX completo. Recomendamos:

- **Linux**: TeX Live
  ```bash
  sudo apt-get install texlive-full
  ```

- **macOS**: MacTeX
  ```bash
  brew install --cask mactex
  ```

- **Windows**: MiKTeX
  - Descargar desde: https://miktex.org/download

### Compilación del Documento Principal

```bash
cd documentacion/

# Método 1: Usando latexmk (recomendado)
latexmk -pdf -bibtex tesis_principal.tex

# Método 2: Compilación manual completa
pdflatex tesis_principal.tex
biber tesis_principal
pdflatex tesis_principal.tex
pdflatex tesis_principal.tex

# Limpiar archivos auxiliares
latexmk -c
```

### Compilación de Documentos Individuales

Si solo quieres compilar un capítulo específico:

```bash
# Fundamentos matemáticos
pdflatex 01_fundamentos_matematicos.tex

# Arquitectura
pdflatex 02_arquitectura_modelo.tex

# Metodología
pdflatex 03_metodologia_experimental.tex

# Resultados
pdflatex 04_resultados_analisis.tex
```

## Uso de Overleaf (Recomendado para Colaboración)

1. Crear un nuevo proyecto en Overleaf (https://www.overleaf.com)
2. Subir todos los archivos `.tex` y `.bib`
3. Configurar documento principal: `tesis_principal.tex`
4. Compilar automáticamente desde la plataforma

**Ventajas de Overleaf:**
- Sin instalación local de LaTeX
- Compilación automática
- Colaboración en tiempo real
- Control de versiones integrado
- Previsualización inmediata

## Contenido de Cada Documento

### 01_fundamentos_matematicos.tex

**Secciones principales:**
- Introducción
- Fundamentos de aprendizaje profundo
- Funciones de pérdida especializadas (Wing, Symmetry, Distance)
- Geometría computacional (Delaunay, transformaciones afines)
- Teoría de regularización (Dropout, Weight Decay)
- Análisis de convergencia
- Métricas de evaluación

**Ecuaciones clave:** 50+ ecuaciones matemáticas detalladas

**Páginas estimadas:** 30-35

### 02_arquitectura_modelo.tex

**Secciones principales:**
- Visión general de la arquitectura
- ResNet-18 backbone (análisis capa por capa)
- Coordinate Attention Module
- Global Average Pooling
- Regression Head con dropout progresivo
- Modelo completo integrado
- Decisiones de diseño arquitectónico
- Fases de entrenamiento

**Tablas:** 10+ tablas de especificaciones técnicas

**Código:** Ejemplos de implementación en PyTorch

**Páginas estimadas:** 35-40

### 03_metodologia_experimental.tex

**Secciones principales:**
- Dataset (957 muestras, 15 landmarks)
- Anatomía de landmarks
- División train/val/test (70/15/15)
- Preprocesamiento (normalización ImageNet)
- Data augmentation (geométrico y fotométrico)
- Protocolo de entrenamiento (4 fases)
- Hiperparámetros (Adam optimizer, learning rates)
- Regularización (dropout, weight decay, early stopping)
- Métricas de evaluación
- Reproducibilidad

**Algoritmos:** 5+ algoritmos detallados

**Páginas estimadas:** 30-35

### 04_resultados_analisis.tex

**Secciones principales:**
- Resultados globales (6.78 px promedio)
- Distribución de calidad clínica (79.6% excelencia)
- Resultados por split (train/val/test)
- Resultados por categoría médica (COVID, Normal, Viral)
- Evolución por fases (baseline → fase 4: -28.3%)
- Análisis por landmark individual
- Simetría bilateral
- Métricas geométricas
- Comparación con métodos baseline
- Análisis de casos extremos
- Curvas de aprendizaje
- Robustez
- Validación clínica (CTR)
- Limitaciones

**Tablas:** 20+ tablas con resultados detallados

**Páginas estimadas:** 40-45

### tesis_principal.tex

**Estructura completa:**
- Portada
- Derechos
- Dedicatoria (opcional)
- Agradecimientos (opcional)
- Resumen (español)
- Abstract (inglés)
- Índices (contenido, figuras, tablas, algoritmos)
- Lista de abreviaturas
- Capítulo 1: Introducción General
- Capítulo 2: Fundamentos Matemáticos (incluye 01_...)
- Capítulo 3: Arquitectura del Modelo (incluye 02_...)
- Capítulo 4: Metodología Experimental (incluye 03_...)
- Capítulo 5: Resultados y Análisis (incluye 04_...)
- Capítulo 6: Conclusiones y Trabajo Futuro
- Apéndices
- Bibliografía

**Páginas estimadas:** 150-170 páginas totales

## Personalización

### Información Personal

Editar en `tesis_principal.tex`:

```latex
\title{
    ...
    [Título de la tesis]
}
\author{
    [Nombre del Autor]
    [Director(es) de Tesis]
}
\date{
    [Universidad]
    [Facultad]
    [Ciudad, País]
    [Fecha]
}
```

### Dedicatoria y Agradecimientos

Reemplazar las secciones marcadas con `[dedicatoria]` y `[agradecimientos]`.

## Preparación para Defensa

### Material Recomendado

1. **Documento completo impreso:** Tesis completa (150-170 páginas)
2. **Capítulos individuales:** Un PDF por capítulo para referencia rápida
3. **Presentación:** Crear slides basados en contenido (no incluido, usar Beamer)
4. **Anexos técnicos:** Código fuente, configuraciones, resultados completos

### Puntos Clave para el Jurado

**Matemáticos:**
- Capítulo 2 (Fundamentos Matemáticos)
- Pruebas de convergencia
- Formulación de Wing Loss y Symmetry Loss
- Geometría de Delaunay

**Expertos en Visión por Computadora:**
- Capítulo 3 (Arquitectura)
- Decisiones de diseño (ResNet-18 vs ResNet-50)
- Coordinate Attention vs Self-Attention
- Transfer learning

**Expertos en IA:**
- Capítulo 4 (Metodología)
- Protocolo de entrenamiento por fases
- Data augmentation
- Regularización
- Reproducibilidad

**Evaluadores clínicos:**
- Capítulo 5 (Resultados)
- Validación clínica (CTR)
- Casos de éxito y fallo
- Aplicabilidad práctica

## Posibles Preguntas del Jurado

### Fundamentos Matemáticos

1. **¿Por qué Wing Loss sobre MSE?**
   - Ver Sección 2.3.1 (01_fundamentos_matematicos.tex)
   - Respuesta: Gradiente adaptativo, precisión sub-píxel

2. **¿Cómo se demuestra la convergencia del optimizador?**
   - Ver Sección 5 (01_fundamentos_matematicos.tex)
   - Teorema de convergencia de Adam

3. **¿Qué propiedades matemáticas garantiza Delaunay?**
   - Ver Sección 4 (01_fundamentos_matematicos.tex)
   - Unicidad, maximin property

### Arquitectura

1. **¿Por qué ResNet-18 y no una arquitectura más grande?**
   - Ver Sección 6.1 (02_arquitectura_modelo.tex)
   - Dataset pequeño (957 muestras), riesgo de overfitting

2. **¿Cómo funciona Coordinate Attention exactamente?**
   - Ver Sección 4 (02_arquitectura_modelo.tex)
   - Pooling direccional, codificación, aplicación de atención

3. **¿Por qué dropout decreciente?**
   - Ver Sección 5.3 (02_arquitectura_modelo.tex)
   - Más regularización donde hay más parámetros

### Metodología

1. **¿Cómo garantizan reproducibilidad?**
   - Ver Sección 7 (03_metodologia_experimental.tex)
   - Seeds fijos, configuraciones versionadas

2. **¿Por qué 70/15/15 split?**
   - Ver Sección 2.3 (03_metodologia_experimental.tex)
   - Balance entre entrenamiento y evaluación

3. **¿Qué data augmentation se aplica?**
   - Ver Sección 3.2 (03_metodologia_experimental.tex)
   - Flip horizontal, rotación, brillo, contraste

### Resultados

1. **¿Cuál es el error clínicamente aceptable?**
   - Ver Sección 2.1 (04_resultados_analisis.tex)
   - < 8.5 píxeles (excelencia clínica)

2. **¿Qué componente aporta más mejora?**
   - Ver Sección 3.2 (04_resultados_analisis.tex)
   - Coordinate Attention (34.6% de mejora total)

3. **¿Cómo se compara con estado del arte?**
   - Ver Sección 4 (04_resultados_analisis.tex)
   - 25-35% mejor que métodos baseline

## Recursos Adicionales

### Documentación del Proyecto

- `../docs/` - Documentación técnica del código
- `../exports/` - Resultados exportados (CSV, NPZ, HDF5)
- `../configs/` - Configuraciones YAML

### Referencias Online

- **Wing Loss Paper:** Feng et al., CVPR 2018
- **ResNet Paper:** He et al., CVPR 2016
- **Coordinate Attention:** Hou et al., CVPR 2021

### Contacto y Soporte

Para preguntas sobre la documentación:
- GitHub Issues: [URL del repositorio]
- Email: [email del autor]

## Licencia

© [Año] [Nombre del Autor]. Todos los derechos reservados.

Esta documentación fue generada con asistencia de Claude Code para la preparación de defensa de tesis.

---

**Última actualización:** [Fecha]
**Versión:** 1.0
**Estado:** Completo y listo para defensa

# Tesis de Maestría: Sistema de Predicción de Landmarks Anatómicos en Radiografías de Tórax

## Descripción

Esta tesis presenta el desarrollo de un sistema automatizado de detección de landmarks anatómicos en radiografías de tórax mediante redes neuronales convolucionales con restricciones geométricas.

**Logros principales:**
- Error radial medio: 8.13 píxeles (excelencia clínica: <8.5px) ✅
- Mejora del 28.3% sobre baseline MSE
- 66.7% de predicciones alcanzan excelencia clínica
- Tiempo de inferencia: <1 segundo
- Hardware: AMD RX 6600 (8GB VRAM) - hardware de consumo

## Estructura del Documento

```
tesis/
├── main.tex                      # Documento principal
├── bibliografia.bib              # Referencias bibliográficas
├── capitulos/
│   ├── 00_resumen.tex           # Resumen/Abstract
│   ├── 01_introduccion.tex      # Introducción
│   ├── 02_estado_del_arte.tex   # Estado del Arte (extenso)
│   ├── 03_marco_teorico.tex     # Marco Teórico
│   ├── 04_metodologia.tex       # Metodología
│   ├── 05_resultados.tex        # Resultados Experimentales
│   ├── 06_discusion.tex         # Discusión
│   └── 07_conclusiones.tex      # Conclusiones
├── apendices/
│   ├── apendice_a_matematicas.tex   # Fundamentos Matemáticos
│   ├── apendice_b_arquitectura.tex  # Arquitectura de Software
│   ├── apendice_c_resultados.tex    # Resultados Completos
│   └── apendice_d_guia_uso.tex      # Guía de Reproducción
├── figuras/                      # Imágenes y gráficos
└── README.md                     # Este archivo
```

## Requisitos para Compilación

### Software Necesario

1. **Distribución LaTeX completa:**
   - **Linux**: `sudo apt-get install texlive-full`
   - **Windows**: [MiKTeX](https://miktex.org/) o [TeX Live](https://www.tug.org/texlive/)
   - **macOS**: [MacTeX](https://www.tug.org/mactex/)

2. **Editor LaTeX (opcional pero recomendado):**
   - [TeXstudio](https://www.texstudio.org/)
   - [Overleaf](https://www.overleaf.com/) (online)
   - [VS Code](https://code.visualstudio.com/) + LaTeX Workshop extension

3. **Biber** (para bibliografía):
   - Generalmente incluido en distribuciones completas de LaTeX

## Compilación del Documento

### Método 1: Línea de Comandos (Recomendado)

```bash
# Navegar al directorio de la tesis
cd tesis/

# Compilación completa (3 pasos necesarios para referencias y bibliografía)
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex

# El documento final estará en: main.pdf
```

### Método 2: Script de Compilación Automática

Crear un archivo `compile.sh`:

```bash
#!/bin/bash
pdflatex -interaction=nonstopmode main.tex
biber main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
echo "Compilación completada: main.pdf"
```

Ejecutar:
```bash
chmod +x compile.sh
./compile.sh
```

### Método 3: Usando latexmk (Compilación Inteligente)

```bash
# Instalar latexmk si no está disponible
sudo apt-get install latexmk  # Linux
# o viene incluido en distribuciones completas

# Compilación automática
latexmk -pdf -bibtex main.tex

# Limpieza de archivos auxiliares
latexmk -c
```

### Método 4: TeXstudio / Overleaf

1. Abrir `main.tex` en el editor
2. Configurar el compilador: `pdflatex` + `biber`
3. Presionar F5 (o botón de compilar)
4. El editor manejará automáticamente las múltiples compilaciones

## Personalización

### Información del Estudiante

Editar en `main.tex` (líneas 100-110):

```latex
\author{[TU NOMBRE COMPLETO]}

\newcommand{\universidad}{[Nombre de tu Universidad]}
\newcommand{\facultad}{[Tu Facultad]}
\newcommand{\programa}{Maestría en [Tu Programa]}
\newcommand{\ciudad}{[Ciudad]}
\newcommand{\pais}{[País]}
\newcommand{\anio}{2025}
```

### Director de Tesis

Editar en la portada (`main.tex`, línea 135):

```latex
\textbf{Director de Tesis:}\\
[Nombre del Director]\\
[Título académico]\\
```

## Contenido de la Tesis

### Capítulos Principales (7)

1. **Introducción** (~10 páginas): Contexto, problema, objetivos, hipótesis
2. **Estado del Arte** (~20 páginas): Revisión exhaustiva de literatura
3. **Marco Teórico** (~15 páginas): Fundamentos matemáticos y conceptuales
4. **Metodología** (~20 páginas): Dataset, arquitectura, entrenamiento
5. **Resultados** (~15 páginas): Experimentos y evaluación
6. **Discusión** (~10 páginas): Interpretación y contexto
7. **Conclusiones** (~7 páginas): Síntesis y trabajo futuro

### Apéndices Técnicos (4)

- **A**: Demostraciones matemáticas detalladas
- **B**: Arquitectura de software y código clave
- **C**: Tablas completas de resultados
- **D**: Guía de reproducción de experimentos

### Extensión Total

- **Estimada**: 100-120 páginas (sin contar apéndices)
- **Con apéndices**: 120-150 páginas
- **Formato**: A4, 12pt, doble espacio en cuerpo principal

## Características del Documento

### Estilo

- **Formato académico formal**: Tercera persona, lenguaje técnico riguroso
- **Idioma**: Español (con Abstract en inglés)
- **Referencias**: Estilo IEEE, gestionadas con BibLaTeX/Biber
- **Numeración**: Capítulos, secciones, ecuaciones, figuras, tablas

### Paquetes LaTeX Utilizados

- `amsmath`, `amsthm`: Matemáticas avanzadas
- `algorithm2e`: Algoritmos
- `listings`: Código fuente (Python)
- `booktabs`: Tablas profesionales
- `hyperref`: Enlaces internos y externos
- `biblatex`: Bibliografía (backend: biber)

## Solución de Problemas

### Error: "Package babel Error: Unknown option 'spanish'"

**Solución**: Instalar paquete de idioma español:
```bash
sudo apt-get install texlive-lang-spanish
```

### Error: "biber not found"

**Solución**: Instalar biber:
```bash
sudo apt-get install biber
```

### Error: "LaTeX Error: File 'algorithm2e.sty' not found"

**Solución**: Instalar paquetes adicionales:
```bash
sudo apt-get install texlive-science
```

### Advertencias sobre Referencias No Resueltas

**Solución**: Es normal en la primera compilación. Ejecutar el ciclo completo:
```bash
pdflatex main.tex
biber main
pdflatex main.tex
pdflatex main.tex
```

## Validación del Documento

Después de compilar, verificar:

- ✅ Todas las referencias bibliográficas aparecen correctamente
- ✅ Todas las ecuaciones están numeradas
- ✅ Todas las figuras y tablas tienen caption
- ✅ El índice de contenidos está completo
- ✅ Las listas de figuras y tablas están generadas
- ✅ Los enlaces internos (cleveref) funcionan
- ✅ No hay "??" en el documento (referencias sin resolver)

## Estadísticas del Documento

- **Capítulos**: 7 principales + 4 apéndices
- **Referencias bibliográficas**: ~70 artículos científicos
- **Ecuaciones**: ~100 ecuaciones numeradas
- **Tablas**: ~40 tablas con datos experimentales
- **Código**: ~15 listings de Python/algoritmos
- **Figuras**: Espacio reservado para ~30 figuras

## Contribuciones Principales de la Tesis

1. **Función de Pérdida Geométrica Completa**: Combinación de Wing Loss + Symmetry + Distance Preservation
2. **Entrenamiento Progresivo en 4 Fases**: Mejora sistemática del 28.3%
3. **Validación Empírica**: Conocimiento del dominio > Complejidad arquitectural
4. **Robustez Multi-Categoría**: COVID-19, Neumonía Viral, Normal
5. **Sistema Completo de Producción**: Código reproducible, documentado, multi-formato

## Autor y Contacto

**Estudiante**: [Tu Nombre]
**Director**: [Nombre del Director]
**Programa**: Maestría en [Programa]
**Universidad**: [Nombre de la Universidad]
**Año**: 2025

## Licencia

Este documento académico está protegido por derechos de autor. El uso, reproducción o distribución debe citar adecuadamente la fuente.

---

**Última actualización**: Enero 2025
**Versión del documento**: 1.0
**Estado**: Completo y listo para compilación

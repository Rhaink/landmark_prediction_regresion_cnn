# Ejercicios Matematicos Practicos para el Proyecto

## Ejercicios Progresivos con Soluciones Detalladas

Este documento complementa la secuencia de aprendizaje con ejercicios practicos que puedes resolver a mano primero, y luego verificar con codigo.

---

## NIVEL 1: Coordenadas y Normalizacion

### Ejercicio 1.1: Normalizacion Basica

**Problema:**
Tienes estos landmarks en una imagen de 224x224 pixeles:
```
Landmark 1: (100, 50)
Landmark 2: (180, 120)
Landmark 3: (45, 200)
```

**Tareas:**
1. Normaliza cada coordenada al rango [0, 1]
2. Si el modelo predice (0.5, 0.3) normalizado, ¿cuales son las coordenadas en pixeles?

**Solucion:**

Parte 1 - Normalizacion:
```
Landmark 1:
x_norm = 100 / 224 = 0.446
y_norm = 50 / 224 = 0.223
Normalizado: (0.446, 0.223)

Landmark 2:
x_norm = 180 / 224 = 0.804
y_norm = 120 / 224 = 0.536
Normalizado: (0.804, 0.536)

Landmark 3:
x_norm = 45 / 224 = 0.201
y_norm = 200 / 224 = 0.893
Normalizado: (0.201, 0.893)
```

Parte 2 - Denormalizacion:
```
Prediccion: (0.5, 0.3)
x_pixel = 0.5 * 224 = 112
y_pixel = 0.3 * 224 = 67.2 ≈ 67
Pixeles: (112, 67)
```

**Codigo verificacion:**
```python
import numpy as np

# Landmarks originales
landmarks = np.array([[100, 50], [180, 120], [45, 200]])

# Normalizacion
landmarks_norm = landmarks / 224
print("Normalizados:", landmarks_norm)

# Denormalizacion
pred_norm = np.array([0.5, 0.3])
pred_pixels = pred_norm * 224
print("Pixeles:", pred_pixels)
```

---

### Ejercicio 1.2: Calculo de Distancia Euclidiana

**Problema:**
El modelo predice landmark en (110, 88) pero el ground truth es (100, 80).
Calcula el error en pixeles.

**Solucion paso a paso:**

```
P1 = (100, 80)  <- Ground truth
P2 = (110, 88)  <- Prediccion

Paso 1: Diferencias
Δx = 110 - 100 = 10
Δy = 88 - 80 = 8

Paso 2: Cuadrados
Δx² = 10² = 100
Δy² = 8² = 64

Paso 3: Suma
Δx² + Δy² = 100 + 64 = 164

Paso 4: Raiz cuadrada
d = √164 = 12.81 pixeles
```

**Codigo verificacion:**
```python
import torch

gt = torch.tensor([100.0, 80.0])
pred = torch.tensor([110.0, 88.0])

# Metodo 1: Manual
diff = pred - gt
distance = torch.sqrt(torch.sum(diff ** 2))
print(f"Distancia (manual): {distance:.2f}px")

# Metodo 2: torch.norm
distance = torch.norm(pred - gt)
print(f"Distancia (torch.norm): {distance:.2f}px")
```

**Ejercicio adicional:**
¿Que distancia es aceptable para excelencia clinica segun el proyecto?

Respuesta: < 8.5 pixeles promedio sobre 15 landmarks

---

### Ejercicio 1.3: Error Promedio de Multiples Landmarks

**Problema:**
Tienes 3 landmarks con estos errores individuales:
```
Landmark 1: 5.2px
Landmark 2: 12.8px
Landmark 3: 7.1px
```

Calcula:
1. Error promedio
2. Error maximo
3. ¿Cumple con el benchmark clinico (<8.5px)?

**Solucion:**

```
1. Error promedio:
   mean = (5.2 + 12.8 + 7.1) / 3
        = 25.1 / 3
        = 8.37px

2. Error maximo:
   max = 12.8px

3. Benchmark:
   8.37 < 8.5 ✓ SI cumple (por poco!)
```

**Codigo:**
```python
import torch

errors = torch.tensor([5.2, 12.8, 7.1])

mean_error = torch.mean(errors)
max_error = torch.max(errors)

print(f"Error promedio: {mean_error:.2f}px")
print(f"Error maximo: {max_error:.2f}px")
print(f"Cumple benchmark (<8.5px): {mean_error < 8.5}")
```

---

## NIVEL 2: Algebra Lineal

### Ejercicio 2.1: Operaciones con Vectores

**Problema:**
```
Vector A = [3, 4]
Vector B = [1, 2]
```

Calcula:
1. A + B
2. A - B
3. 2 * A
4. Producto punto A · B
5. Norma ||A||₂

**Solucion:**

```
1. Suma de vectores:
   A + B = [3+1, 4+2] = [4, 6]

2. Resta de vectores:
   A - B = [3-1, 4-2] = [2, 2]

3. Multiplicacion escalar:
   2*A = [2*3, 2*4] = [6, 8]

4. Producto punto:
   A · B = 3*1 + 4*2 = 3 + 8 = 11

5. Norma L2:
   ||A||₂ = √(3² + 4²)
          = √(9 + 16)
          = √25
          = 5
```

**Codigo:**
```python
import torch

A = torch.tensor([3.0, 4.0])
B = torch.tensor([1.0, 2.0])

print("Suma:", A + B)
print("Resta:", A - B)
print("Escalar:", 2 * A)
print("Producto punto:", torch.dot(A, B))
print("Norma L2:", torch.norm(A, p=2))
```

---

### Ejercicio 2.2: Reshape de Landmarks

**Problema:**
Tienes 3 landmarks en formato plano:
```
landmarks_flat = [x1, y1, x2, y2, x3, y3] = [100, 50, 180, 120, 45, 200]
```

Transforma a formato matricial (3, 2) a mano y con codigo.

**Solucion:**

Formato matricial:
```
[[x1, y1],     [[100,  50],
 [x2, y2],  =   [180, 120],
 [x3, y3]]      [ 45, 200]]
```

**Codigo:**
```python
import torch

landmarks_flat = torch.tensor([100, 50, 180, 120, 45, 200])

# Reshape
landmarks_2d = landmarks_flat.view(3, 2)
print("Formato 2D:\n", landmarks_2d)

# Acceder a landmark especifico
landmark_2 = landmarks_2d[1]  # Segundo landmark
print("Landmark 2:", landmark_2)  # [180, 120]

# Acceder a todas las coordenadas X
x_coords = landmarks_2d[:, 0]
print("Todas las X:", x_coords)  # [100, 180, 45]
```

**Ejercicio adicional:**
En el proyecto real, ¿cual es el shape de un batch de 8 imagenes con 15 landmarks?

Respuesta: (8, 30) en formato plano, o (8, 15, 2) en formato matricial

---

### Ejercicio 2.3: Calculo de Centro de Masa

**Problema:**
Calcula el centro de masa (centroid) de estos 3 landmarks:
```
L1 = (100, 50)
L2 = (180, 120)
L3 = (45, 200)
```

**Solucion:**

```
Centro de masa = promedio de coordenadas

x_centro = (100 + 180 + 45) / 3 = 325 / 3 = 108.33
y_centro = (50 + 120 + 200) / 3 = 370 / 3 = 123.33

Centroid = (108.33, 123.33)
```

**Codigo:**
```python
import torch

landmarks = torch.tensor([[100.0, 50.0],
                         [180.0, 120.0],
                         [45.0, 200.0]])

# Centro de masa
centroid = torch.mean(landmarks, dim=0)
print("Centroid:", centroid)

# Verificacion manual
x_centro = (100 + 180 + 45) / 3
y_centro = (50 + 120 + 200) / 3
print(f"Manual: ({x_centro:.2f}, {y_centro:.2f})")
```

**Aplicacion:**
En Symmetry Loss, el eje mediastinal se calcula como promedio ponderado de landmarks centrales.

---

## NIVEL 3: Calculo - Derivadas

### Ejercicio 3.1: Derivadas Basicas

**Problema:**
Calcula las derivadas de:
```
1. f(x) = x²
2. f(x) = 3x³
3. f(x) = 2x + 5
4. f(x) = x² + 2x + 1
```

**Soluciones:**

```
1. f(x) = x²
   f'(x) = 2x

2. f(x) = 3x³
   f'(x) = 3 * 3x² = 9x²

3. f(x) = 2x + 5
   f'(x) = 2

4. f(x) = x² + 2x + 1
   f'(x) = 2x + 2
```

**Verificacion numerica:**
```python
# Derivada aproximada numerica
def numerical_derivative(f, x, h=0.0001):
    return (f(x + h) - f(x)) / h

# Funcion 1: f(x) = x²
f1 = lambda x: x**2
x = 3
print(f"f(x)=x², x=3")
print(f"Derivada analitica: 2*3 = {2*3}")
print(f"Derivada numerica: {numerical_derivative(f1, x):.4f}")

# Funcion 4: f(x) = x² + 2x + 1
f4 = lambda x: x**2 + 2*x + 1
print(f"\nf(x)=x²+2x+1, x=3")
print(f"Derivada analitica: 2*3+2 = {2*3+2}")
print(f"Derivada numerica: {numerical_derivative(f4, x):.4f}")
```

---

### Ejercicio 3.2: Derivada de MSE Loss

**Problema:**
Derivar MSE loss respecto a la prediccion:
```
L = (y_pred - y_true)²
```

Calcula ∂L/∂y_pred cuando:
- y_pred = 10
- y_true = 8

**Solucion:**

```
L = (y_pred - y_true)²

Derivada usando regla de la cadena:
∂L/∂y_pred = 2 * (y_pred - y_true) * ∂(y_pred - y_true)/∂y_pred
           = 2 * (y_pred - y_true) * 1
           = 2 * (y_pred - y_true)

Evaluando en y_pred=10, y_true=8:
∂L/∂y_pred = 2 * (10 - 8) = 2 * 2 = 4
```

**Interpretacion:**
- Gradiente positivo (4) → loss aumenta si y_pred aumenta
- Para minimizar loss, debemos DISMINUIR y_pred
- Actualizacion: y_pred_nuevo = 10 - lr * 4

**Codigo verificacion:**
```python
import torch

y_pred = torch.tensor([10.0], requires_grad=True)
y_true = torch.tensor([8.0])

# Forward
loss = (y_pred - y_true) ** 2

# Backward
loss.backward()

print(f"Loss: {loss.item()}")
print(f"Gradiente (PyTorch): {y_pred.grad.item()}")
print(f"Gradiente (manual): {2 * (10 - 8)}")
```

---

### Ejercicio 3.3: Regla de la Cadena

**Problema:**
Funcion compuesta:
```
f(x) = (2x + 1)³
```

Calcula f'(x) usando regla de la cadena.

**Solucion:**

```
Sea:
u(x) = 2x + 1  (funcion interior)
g(u) = u³      (funcion exterior)

Entonces: f(x) = g(u(x))

Regla de la cadena:
f'(x) = g'(u) * u'(x)

Paso 1: Derivadas parciales
g'(u) = 3u²
u'(x) = 2

Paso 2: Componer
f'(x) = 3u² * 2 = 6u²

Paso 3: Sustituir u
f'(x) = 6(2x + 1)²

Ejemplo numerico en x=1:
f'(1) = 6(2*1 + 1)² = 6(3)² = 6*9 = 54
```

**Codigo:**
```python
import torch

x = torch.tensor([1.0], requires_grad=True)

# Forward
u = 2*x + 1
f = u ** 3

# Backward
f.backward()

print(f"f(1) = {f.item()}")
print(f"f'(1) = {x.grad.item()}")
print(f"Manual: 6*(2*1+1)² = {6*(2*1+1)**2}")
```

**Conexion a backpropagation:**
Backprop aplica regla de la cadena recursivamente a traves de capas:
```
Loss -> Output Layer -> Hidden Layer -> Input Layer
```

---

## NIVEL 4: Funciones de Perdida

### Ejercicio 4.1: Comparar MSE vs MAE

**Problema:**
Predicciones y ground truth:
```
GT:   [10, 20, 30]
Pred: [12, 25, 28]
```

Calcula:
1. MSE Loss
2. MAE Loss (Mean Absolute Error)

**Solucion:**

```
Errores:
e1 = 12 - 10 = 2
e2 = 25 - 20 = 5
e3 = 28 - 30 = -2

MSE (Mean Squared Error):
MSE = (e1² + e2² + e3²) / 3
    = (2² + 5² + (-2)²) / 3
    = (4 + 25 + 4) / 3
    = 33 / 3
    = 11.0

MAE (Mean Absolute Error):
MAE = (|e1| + |e2| + |e3|) / 3
    = (|2| + |5| + |-2|) / 3
    = (2 + 5 + 2) / 3
    = 9 / 3
    = 3.0
```

**Codigo:**
```python
import torch
import torch.nn as nn

gt = torch.tensor([10.0, 20.0, 30.0])
pred = torch.tensor([12.0, 25.0, 28.0])

# MSE
mse_loss = nn.MSELoss()
mse = mse_loss(pred, gt)
print(f"MSE: {mse.item():.2f}")

# MAE (L1 Loss)
mae_loss = nn.L1Loss()
mae = mae_loss(pred, gt)
print(f"MAE: {mae.item():.2f}")
```

**Observacion:**
MSE penaliza mas los errores grandes (5 -> 25) que MAE (5 -> 5)

---

### Ejercicio 4.2: Wing Loss Manual

**Problema:**
Implementa Wing Loss paso a paso para un solo error.

Parametros: ω=10, ε=2
Error: |y_pred - y_true| = 5

**Solucion:**

```
Wing Loss formula:
Wing(x) = {
    ω * ln(1 + |x|/ε)     si |x| < ω
    |x| - C               si |x| ≥ ω
}

donde C = ω - ω*ln(1 + ω/ε)

Paso 1: Calcular C
C = 10 - 10*ln(1 + 10/2)
  = 10 - 10*ln(1 + 5)
  = 10 - 10*ln(6)
  = 10 - 10*1.7918
  = 10 - 17.918
  = -7.918

Paso 2: Decidir regimen
|x| = 5
¿5 < 10? SI -> usar regimen logaritmico

Paso 3: Calcular Wing Loss
Wing(5) = 10 * ln(1 + 5/2)
        = 10 * ln(1 + 2.5)
        = 10 * ln(3.5)
        = 10 * 1.253
        = 12.53
```

**Codigo:**
```python
import torch
import math

def wing_loss_single(error, omega=10.0, epsilon=2.0):
    # Precalcular C
    C = omega - omega * math.log(1 + omega / epsilon)

    # Decidir regimen
    if abs(error) < omega:
        # Regimen logaritmico
        loss = omega * math.log(1 + abs(error) / epsilon)
    else:
        # Regimen lineal
        loss = abs(error) - C

    return loss

error = 5
loss = wing_loss_single(error)
print(f"Wing Loss para error={error}: {loss:.2f}")

# Comparar con MSE
mse_loss = error ** 2
print(f"MSE para error={error}: {mse_loss}")
```

**Ejercicio adicional:**
Grafica Wing Loss vs MSE para errores de 0 a 20 pixeles.

---

### Ejercicio 4.3: Calcular Simetria

**Problema:**
Landmarks de pulmones (simplificado):
```
Apice izquierdo (L2): (80, 50)
Apice derecho (L3):   (140, 48)
Centro imagen:        x=112
```

¿Cual es el error de simetria?

**Solucion:**

```
Paso 1: Distancias al centro
dist_izq = |80 - 112| = 32
dist_der = |140 - 112| = 28

Paso 2: Error de simetria
error_simetria = |dist_izq - dist_der|
               = |32 - 28|
               = 4 pixeles

Interpretacion:
Apice izquierdo esta 4 pixeles mas lejos del centro
que apice derecho (asimetria leve)
```

**Codigo:**
```python
import torch

apex_left = torch.tensor([80.0, 50.0])
apex_right = torch.tensor([140.0, 48.0])
center_x = 112.0

# Distancias al centro
dist_left = torch.abs(apex_left[0] - center_x)
dist_right = torch.abs(apex_right[0] - center_x)

# Error de simetria
symmetry_error = torch.abs(dist_left - dist_right)

print(f"Distancia izquierda: {dist_left:.2f}px")
print(f"Distancia derecha: {dist_right:.2f}px")
print(f"Error de simetria: {symmetry_error:.2f}px")
```

**Ejercicio adicional:**
Si queremos simetria perfecta, ¿donde deberia estar el apice derecho?

Respuesta: x_derecho = 2*112 - 80 = 144, entonces (144, 50)

---

## NIVEL 5: Geometria Computacional

### Ejercicio 5.1: Reflexion de Punto

**Problema:**
Refleja punto P=(80, 50) sobre eje vertical x=112

**Solucion:**

```
Formula de reflexion:
x_reflected = 2 * axis_x - x_original
y_reflected = y_original  (eje vertical)

Calculo:
x_reflected = 2 * 112 - 80
            = 224 - 80
            = 144

y_reflected = 50

P_reflected = (144, 50)
```

**Verificacion:**
```
Distancia de P al eje:
dist_original = |80 - 112| = 32

Distancia de P_reflected al eje:
dist_reflected = |144 - 112| = 32

✓ Distancias iguales -> reflexion correcta
```

**Codigo:**
```python
import torch

def mirror_point(point, axis_x):
    """Reflejar punto sobre eje vertical"""
    mirrored = point.clone()
    mirrored[0] = 2 * axis_x - point[0]
    # Y no cambia
    return mirrored

point = torch.tensor([80.0, 50.0])
axis_x = 112.0

mirrored = mirror_point(point, axis_x)
print(f"Original: {point}")
print(f"Reflejado: {mirrored}")

# Verificar distancias
dist_orig = torch.abs(point[0] - axis_x)
dist_mirr = torch.abs(mirrored[0] - axis_x)
print(f"Distancias iguales: {torch.isclose(dist_orig, dist_mirr)}")
```

---

### Ejercicio 5.2: Triangulo Simple

**Problema:**
Triangulo con vertices:
```
A = (0, 0)
B = (10, 0)
C = (5, 10)
```

Calcula:
1. Perimetro
2. Area

**Solucion:**

```
1. Perimetro:
Lado AB: d(A,B) = √[(10-0)² + (0-0)²] = √100 = 10
Lado BC: d(B,C) = √[(5-10)² + (10-0)²] = √(25+100) = √125 = 11.18
Lado CA: d(C,A) = √[(0-5)² + (0-10)²] = √(25+100) = √125 = 11.18

Perimetro = 10 + 11.18 + 11.18 = 32.36

2. Area (formula general):
Area = 0.5 * |x_A(y_B - y_C) + x_B(y_C - y_A) + x_C(y_A - y_B)|
     = 0.5 * |0(0-10) + 10(10-0) + 5(0-0)|
     = 0.5 * |0 + 100 + 0|
     = 0.5 * 100
     = 50
```

**Codigo:**
```python
import torch

A = torch.tensor([0.0, 0.0])
B = torch.tensor([10.0, 0.0])
C = torch.tensor([5.0, 10.0])

# Perimetro
side_AB = torch.norm(B - A)
side_BC = torch.norm(C - B)
side_CA = torch.norm(A - C)
perimeter = side_AB + side_BC + side_CA

print(f"Perimetro: {perimeter:.2f}")

# Area (formula general)
area = 0.5 * torch.abs(
    A[0]*(B[1]-C[1]) + B[0]*(C[1]-A[1]) + C[0]*(A[1]-B[1])
)
print(f"Area: {area:.2f}")
```

---

### Ejercicio 5.3: Numero de Triangulos en Delaunay

**Problema:**
Para n puntos en posicion general (no colineales), la triangulacion de Delaunay genera aproximadamente 2n - 5 triangulos.

¿Cuantos triangulos esperas para 15 landmarks?

**Solucion:**

```
Formula: T ≈ 2n - 5

Para n=15:
T ≈ 2(15) - 5
T ≈ 30 - 5
T ≈ 25 triangulos
```

**Verificacion con codigo real:**
```python
import numpy as np
from scipy.spatial import Delaunay

# Generar 15 puntos aleatorios
np.random.seed(42)
landmarks = np.random.rand(15, 2) * 224

# Triangular
tri = Delaunay(landmarks)

print(f"Numero de landmarks: {len(landmarks)}")
print(f"Numero de triangulos: {len(tri.simplices)}")
print(f"Formula teorica: 2*15-5 = {2*15-5}")
```

**Resultado esperado:**
```
Numero de landmarks: 15
Numero de triangulos: 25
Formula teorica: 2*15-5 = 25
```

---

## NIVEL 6: Problemas Integrados

### Ejercicio 6.1: Pipeline Completo Mini

**Problema:**
Simula un paso de entrenamiento completo:

1. Batch de 2 imagenes con 3 landmarks cada una
2. Ground truth y predicciones dadas
3. Calcula MSE loss
4. Calcula gradientes
5. Actualiza pesos (1 parametro simple)

**Codigo completo:**
```python
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Datos
gt = torch.tensor([
    [0.5, 0.3, 0.7, 0.4, 0.4, 0.6],  # Imagen 1
    [0.4, 0.5, 0.6, 0.5, 0.5, 0.7]   # Imagen 2
])  # (2, 6) = (batch, 3 landmarks * 2 coords)

# 2. Modelo simple (1 capa)
model = nn.Linear(6, 6, bias=False)
with torch.no_grad():
    model.weight.copy_(torch.eye(6))  # Peso inicial = identidad

# 3. Optimizer
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 4. Forward
pred = model(gt)  # Prediccion inicial = gt (peso=identidad)

# 5. Loss
criterion = nn.MSELoss()
loss = criterion(pred, gt)

print("=== ANTES DE ENTRENAMIENTO ===")
print(f"Prediccion:\n{pred}")
print(f"Loss: {loss.item():.6f}")

# 6. Backward
optimizer.zero_grad()
loss.backward()

print("\n=== GRADIENTES ===")
print(f"Gradientes:\n{model.weight.grad}")

# 7. Update
optimizer.step()

print("\n=== DESPUES DE UPDATE ===")
pred_new = model(gt)
loss_new = criterion(pred_new, gt)
print(f"Nueva prediccion:\n{pred_new}")
print(f"Nuevo loss: {loss_new.item():.6f}")
```

---

### Ejercicio 6.2: Comparar Losses

**Problema:**
Prediccion con 3 landmarks:
```
GT:   [(100, 80), (150, 120), (50, 180)]
Pred: [(105, 85), (148, 125), (52, 178)]
```

Calcula y compara:
1. MSE Loss
2. Wing Loss (ω=10, ε=2)
3. Pixel Error promedio

**Solucion:**

```python
import torch
import torch.nn as nn
import math

# Datos
gt = torch.tensor([[100, 80], [150, 120], [50, 180]], dtype=torch.float)
pred = torch.tensor([[105, 85], [148, 125], [52, 178]], dtype=torch.float)

# Flatten para losses
gt_flat = gt.view(-1)  # (6,)
pred_flat = pred.view(-1)

# 1. MSE Loss
mse_loss = nn.MSELoss()
mse = mse_loss(pred_flat, gt_flat)
print(f"MSE Loss: {mse.item():.4f}")

# 2. Wing Loss (simplificado)
def wing_loss_batch(pred, gt, omega=10.0, epsilon=2.0):
    C = omega - omega * math.log(1 + omega / epsilon)
    diff = torch.abs(pred - gt)

    # Mascaras para regimenes
    mask_log = diff < omega
    mask_lin = ~mask_log

    # Calcular loss
    loss_log = omega * torch.log(1 + diff[mask_log] / epsilon)
    loss_lin = diff[mask_lin] - C

    # Combinar
    total_loss = torch.cat([loss_log, loss_lin]).mean()
    return total_loss

wing = wing_loss_batch(pred_flat, gt_flat)
print(f"Wing Loss: {wing.item():.4f}")

# 3. Pixel Error promedio
distances = torch.norm(pred - gt, dim=1)  # (3,)
pixel_error = torch.mean(distances)
print(f"Pixel Error: {pixel_error.item():.2f}px")

# Comparacion
print(f"\n=== COMPARACION ===")
print(f"MSE penaliza mas (cuadratico): {mse.item():.4f}")
print(f"Wing mas balanceado: {wing.item():.4f}")
print(f"Error real en pixeles: {pixel_error.item():.2f}px")
```

---

## Proyecto Final: Mini-Modelo de Landmarks

### Desafio Completo

Implementa un modelo mini que:
1. Toma 5 landmarks (10 coords) como input
2. Tiene 1 capa oculta de 20 neuronas
3. Output: 5 landmarks (10 coords)
4. Entrena con MSE loss
5. Evalua con pixel error

**Codigo plantilla:**
```python
import torch
import torch.nn as nn
import torch.optim as optim

class MiniLandmarkModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(20, 10)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

# Datos dummy (10 samples, 5 landmarks cada uno)
torch.manual_seed(42)
X = torch.rand(10, 10)  # Inputs normalizados [0,1]
y = X + torch.randn(10, 10) * 0.05  # Targets con ruido

# Modelo
model = MiniLandmarkModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Entrenamiento
print("=== ENTRENAMIENTO ===")
for epoch in range(100):
    # Forward
    pred = model(X)
    loss = criterion(pred, y)

    # Backward
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        # Calcular pixel error
        pred_2d = pred.view(-1, 5, 2)
        y_2d = y.view(-1, 5, 2)
        pixel_error = torch.mean(torch.norm(pred_2d - y_2d, dim=2) * 224)

        print(f"Epoch {epoch}: Loss={loss.item():.4f}, "
              f"Pixel Error={pixel_error.item():.2f}px")

# Evaluacion final
print("\n=== EVALUACION FINAL ===")
with torch.no_grad():
    pred_final = model(X)
    pred_2d = pred_final.view(-1, 5, 2)
    y_2d = y.view(-1, 5, 2)
    pixel_errors = torch.mean(torch.norm(pred_2d - y_2d, dim=2), dim=1) * 224

    print(f"Pixel errors por muestra: {pixel_errors}")
    print(f"Error promedio: {pixel_errors.mean():.2f}px")
    print(f"Error maximo: {pixel_errors.max():.2f}px")
    print(f"Error minimo: {pixel_errors.min():.2f}px")
```

---

## Respuestas Rapidas a Preguntas Frecuentes

**Q1: ¿Por que normalizar coordenadas a [0,1]?**
A: Estabilidad numerica + independencia de resolucion + mejor convergencia

**Q2: ¿Por que usar norma L2 en vez de L1?**
A: L2 diferenciable en 0, penaliza mas outliers, metrica estandar para coordenadas

**Q3: ¿Por que Wing Loss es mejor que MSE?**
A: Combina precision fina (log) con robustez (linear), diseñado para landmarks

**Q4: ¿Como se calcula automaticamente backprop?**
A: PyTorch construye grafo computacional, aplica regla cadena recursivamente

**Q5: ¿Por que learning rates diferentes?**
A: Backbone preentrenado (ajuste fino) vs Head nuevo (aprendizaje rapido)

**Q6: ¿Cuantos triangulos genera Delaunay?**
A: Aproximadamente 2n-5 para n puntos (25 triangulos para 15 landmarks)

**Q7: ¿Que es excelencia clinica?**
A: Error promedio <8.5 pixeles, permite uso medico real

---

## Recursos Adicionales

**Para practicar mas:**
1. Implement Wing Loss desde cero (sin mirar codigo)
2. Crear visualizaciones de funciones loss
3. Entrenar modelo en dataset real pequeño
4. Implementar data augmentation geometrica simple

**Verificacion de comprension:**
Si puedes resolver estos ejercicios SIN mirar soluciones, estas listo para:
- Entender papers de Deep Learning
- Debuggear modelos propios
- Diseñar arquitecturas custom
- Implementar funciones loss especializadas

**Siguiente nivel:**
- Attention mechanisms
- Transformers
- Geometric deep learning
- Uncertainty estimation

FIN

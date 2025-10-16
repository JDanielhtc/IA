# ============================================
# COMPUERTA LÓGICA AND - PERCEPTRÓN SIMPLE
# Lee del Excel si está bien estructurado, o usa datos por defecto
# ============================================

import numpy as np
import pandas as pd
import os

# -----------------------------------
# 1. Intentar leer el Excel
# -----------------------------------
nombre_archivo = "Modelo_AND_Bipolar.xlsx"

if os.path.exists(nombre_archivo):
    try:
        df = pd.read_excel(nombre_archivo)
        print(f"Archivo '{nombre_archivo}' leído correctamente.")
        print("Columnas encontradas:", list(df.columns))

        # Intentamos detectar columnas relevantes
        posibles_x = [col for col in df.columns if "x" in col.lower() or "entrada" in col.lower()]
        posible_y = [col for col in df.columns if "y" in col.lower() or "salida" in col.lower()]

        if len(posibles_x) >= 2 and len(posible_y) >= 1:
            entradas = df[posibles_x[:2]].values
            salidas_deseadas = df[posible_y[0]].values
        else:
            print("No se detectaron columnas adecuadas en el Excel. Se usarán datos por defecto.")
            entradas = np.array([[0,0],[0,1],[1,0],[1,1]])
            salidas_deseadas = np.array([0,0,0,1])
    except Exception as e:
        print("Error al leer el Excel:", e)
        entradas = np.array([[0,0],[0,1],[1,0],[1,1]])
        salidas_deseadas = np.array([0,0,0,1])
else:
    print("No se encontró el archivo Excel. Usando datos por defecto.")
    entradas = np.array([[0,0],[0,1],[1,0],[1,1]])
    salidas_deseadas = np.array([0,0,0,1])

# -----------------------------------
# 2. Inicialización de parámetros
# -----------------------------------
np.random.seed(1)
pesos = np.random.rand(3) - 0.5  # W1, W2, bias
alfa = 0.1                       # Tasa de aprendizaje
epocas = 20

# -----------------------------------
# 3. Entrenamiento del perceptrón
# -----------------------------------
for epoca in range(epocas):
    errores = 0
    for i in range(len(entradas)):
        x = np.append(entradas[i], 1)
        y_deseada = salidas_deseadas[i]
        suma = np.dot(x, pesos)
        y_obtenida = 1 if suma >= 0 else 0
        error = y_deseada - y_obtenida
        errores += abs(error)
        pesos = pesos + alfa * error * x

    print(f"Epoca {epoca+1}: Errores = {errores}")
    if errores == 0:
        print("La red ha aprendido correctamente la compuerta AND.")
        break

# -----------------------------------
# 4. Resultados finales
# -----------------------------------
print("\nPesos finales:")
print(f"W1 = {pesos[0]:.3f}, W2 = {pesos[1]:.3f}, Bias = {pesos[2]:.3f}")
print(f"Tasa de aprendizaje (alfa): {alfa}")

# -----------------------------------
# 5. Prueba final
# -----------------------------------
print("\nPrueba del modelo aprendido:")
for i in range(len(entradas)):
    x = np.append(entradas[i], 1)
    salida = 1 if np.dot(x, pesos) >= 0 else 0
    print(f"Entrada: {entradas[i]} -> Salida: {salida}")

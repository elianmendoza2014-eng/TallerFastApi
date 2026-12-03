import joblib 
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Predecir precios de viviendas segun la superficie en m2 

# Datos de entrenamiento X y Y 
x = np.array ([[70], [80], [90], [100], [110], [120], [130], [140], [150]]) # metros cuadrados de superficie
y = np.array ([420000000, 800000000, 900000000 , 1000000000, 1100000000, 1200000000, 1300000000, 1400000000, 1500000000]) # precios de las viviendas en pesos colombianos

# ENtrenar el modelo de regresion lineal
model = LinearRegression()
model.fit(x, y)

# # Predicciones de prueba
# y_pred = model.predict(x)

# # imprimir los coeficientes del modelo
# print("Coeficiente de regresion lineal:", model.coef_)
# print("Termino independiente:", model.intercept_)

# # Grafocar datps reales
# plt.scatter(x, y, color='red', label='Datos reales')

# # Graficar la inea de regresion
# plt.plot(x, y_pred, color='blue', label='Linea de regresion')

# # Agregar etiquetas y titulo
# plt.xlabel('Superficie (m2)')
# plt.ylabel('Precio (COP)')
# plt.title('Regresion lineal: Precio de vivienda vs Superficie')
# plt.legend()
# plt.grid(True)


# # Mostrar la grafica
# plt.show()

# Guardar "Serializar" el modelo entrenado en un archivo
# BASE_DIR = Path(__file__).resolve().parent
# MODEL_PATH = BASE_DIR / "model/linear_model.joblib"

# joblib.dump(model, MODEL_PATH)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model/linear_model.joblib"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
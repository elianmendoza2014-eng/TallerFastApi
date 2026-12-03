<div align="center">

# T3 Machine Learning

**Cuatro proyectos de aprendizaje automático desarrollados en Python, listos para ejecutar y probar.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Django](https://img.shields.io/badge/Django-092E20?logo=django&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

> Proyecto del trimestre 3 de **Análisis y Desarrollo de Software (SENA)**. Reúne un chatbot de Telegram, un detector facial con visión por computadora, un clasificador de diagnósticos médicos y un tasador de viviendas.

## Navegación

- [Chatbot](#chatbot)
- [Computer Vision](#computer-vision)
- [Random Forest](#random-forest)
- [Regresión lineal](#regresión-lineal)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Autor](#autor)

## Chatbot

Bot interactivo para Telegram desarrollado con `pyTelegramBotAPI`. Responde a comandos básicos como `/start` y `/help` con un saludo y replica los mensajes de texto enviados por el usuario.

| | |
|---|---|
| **Tecnología** | Python, pyTelegramBotAPI |
| **Ejecución** | Local (el proceso debe mantenerse activo en consola) |

<details>
<summary>Ejecutar localmente</summary>

Crea el archivo `.env` dentro de `ml_models/chatbot/` con el token entregado por BotFather:

```powershell
cd T3_machinelearning/ml_models/chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python bot.py
Computer Vision
Sistema híbrido de detección facial. Procesa imágenes estáticas (rostros.webp) mediante OpenCV y un clasificador Haar en cascada (haarcascade_frontalface_default.xml) desde Python para generar la salida marcada (resultado.jpg), e incorpora una interfaz web con detección en tiempo real mediante cámara web usando face-api.js en el navegador.

Tecnología	Python, OpenCV, Jupyter Notebook, HTML5, Tailwind CSS, face-api.js
Ejecución	Local
Procesamiento de imagen en Python: Abre ml_models/computer_vision/main.ipynb y ejecuta las celdas para generar frontend/resultado.jpg.

Visualización en interfaz web:

PowerShell
cd T3_machinelearning/ml_models/computer_vision/frontend
python -m http.server 8080
Abre http://localhost:8080 en tu navegador (o abre index.html directamente).

Random Forest
Clasificador interactivo construido con Streamlit. Evalúa 34 variables clínicas (signos vitales, factores de riesgo y síntomas) y estima la probabilidad de cinco diagnósticos: infarto, neumonía, gripe, ansiedad y gastroenteritis.

Modelo	RandomForestClassifier de 200 árboles
Datos	5.000 registros sintéticos (70 % entrenamiento y 30 % prueba)
Tecnología	Streamlit, scikit-learn, pandas, Plotly
Desde la carpeta T3_machinelearning en PowerShell:

PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r ml_models/random_forest/requirements.txt
python ml_models/random_forest/1.Crear_dataset.py
python ml_models/random_forest/2.Entrenar_modelo.py
streamlit run ml_models/random_forest/3.Predecir_enfermedad.py
La aplicación abrirá en http://localhost:8501. Para detenerla, pulsa Ctrl+C.

[!IMPORTANT]
Los datos utilizados son sintéticos y tienen fines exclusivamente académicos. No sustituyen el criterio ni el diagnóstico de un profesional de la salud.

Regresión lineal
Tasador de viviendas estructurado en dos servicios independientes: una interfaz web desarrollada en Django y una API en FastAPI que ejecuta el modelo predictivo. Recibe el área en metros cuadrados y estima el valor comercial en pesos colombianos (COP).

Tecnología	Django, FastAPI, scikit-learn
Ejecución	Local
PowerShell
# Terminal 1: Backend (API)
cd T3_machinelearning/ml_models/linear_regression/backend
uvicorn main:app --reload --port 8000

# Terminal 2: Frontend (Django)
cd T3_machinelearning/ml_models/linear_regression/frontend
python manage.py runserver
[!NOTE]
El valor calculado es una aproximación estadística y no reemplaza un avalúo inmobiliario profesional.

Estructura del repositorio
Plaintext
T3_machinelearning/
├── data_load/                             # Notebooks y scripts de carga de datos
├── ml_models/
│   ├── chatbot/                           # Chatbot de Telegram
│   ├── computer_vision/
│   │   ├── frontend/
│   │   │   ├── index.html                 # Interfaz web (foto + cámara en vivo)
│   │   │   └── resultado.jpg              # Imagen procesada por OpenCV
│   │   ├── haarcascade_frontalface_default.xml
│   │   ├── main.ipynb                     # Notebook con detección en OpenCV
│   │   └── rostros.webp                   # Imagen de prueba original
│   ├── linear_regression/
│   │   ├── backend/                       # API con FastAPI y modelo entrenado
│   │   └── frontend/                      # Interfaz web con Django
│   └── random_forest/
│       ├── data/                          # Datasets generados
│       ├── ml_models/                     # Modelos serializados (.pkl)
│       ├── 1.Crear_dataset.py
│       ├── 2.Entrenar_modelo.py
│       ├── 3.Predecir_enfermedad.py
│       └── requirements.txt
└── README.md
Autor
Elián Mendoza Arango

Análisis y Desarrollo de Software — SENA
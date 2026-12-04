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

- [Despliegues en la nube](#despliegues-en-la-nube)
- [Chatbot](#chatbot)
- [Computer Vision](#computer-vision)
- [Random Forest](#random-forest)
- [Regresión lineal](#regresión-lineal)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Autor](#autor)

## Despliegues en la nube

| Proyecto | Plataforma | Enlace |
|---|---|---|
| **Chatbot de Telegram** | Ejecución local | Requiere mantener el proceso activo |
| **Random Forest** | Streamlit Community Cloud | [Abrir aplicación](https://tallerfastapi-hbzqjsyhklcxcljm92ng9d.streamlit.app/) |
| **Regresión lineal (API)** | Railway | [Documentación `/docs`](https://linear-regression-api-production.up.railway.app/docs) |
| **Regresión lineal (Interfaz)** | Railway | [Abrir aplicación](https://computer-vision-api-production-1ab3a4ed.up.railway.app) |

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
```

</details>

## Computer Vision

Sistema híbrido de detección facial. Procesa imágenes estáticas (`rostros.webp`) mediante OpenCV y un clasificador Haar en cascada (`haarcascade_frontalface_default.xml`) desde Python para generar la salida marcada (`resultado.jpg`), e incorpora una interfaz web con detección en tiempo real mediante cámara web usando `face-api.js` en el navegador.

| | |
|---|---|
| **Tecnología** | Python, OpenCV, FastAPI, Jupyter Notebook, HTML5, Tailwind CSS, face-api.js |
| **Ejecución** | API en Render (`/docs`) e Interfaz en Vercel |

<details>
<summary>Ejecutar localmente</summary>

Procesamiento de imagen en Python: abre `ml_models/computer_vision/main.ipynb` y ejecuta las celdas para generar `frontend/resultado.jpg`.

Visualización en interfaz web:

```powershell
cd T3_machinelearning/ml_models/computer_vision/frontend
python -m http.server 8080
```

Abre `http://localhost:8080` en tu navegador (o abre `index.html` directamente).

</details>

## Random Forest

Clasificador interactivo construido con Streamlit. Evalúa 34 variables clínicas (signos vitales, factores de riesgo y síntomas) y estima la probabilidad de cinco diagnósticos: infarto, neumonía, gripe, ansiedad y gastroenteritis.

| | |
|---|---|
| **Modelo** | `RandomForestClassifier` de 200 árboles |
| **Datos** | 5.000 registros sintéticos (70 % entrenamiento y 30 % prueba) |
| **Tecnología** | Streamlit, scikit-learn, pandas, Plotly |
| **Despliegue** | Streamlit Community Cloud — [Abrir aplicación](https://tallerfastapi-hbzqjsyhklcxcljm92ng9d.streamlit.app/) |

<details>
<summary>Ejecutar localmente</summary>

Desde la carpeta `T3_machinelearning` en PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r ml_models/random_forest/requirements.txt
python ml_models/random_forest/1.Crear_dataset.py
python ml_models/random_forest/2.Entrenar_modelo.py
streamlit run ml_models/random_forest/3.Predecir_enfermedad.py
```

La aplicación abrirá en `http://localhost:8501`. Para detenerla, pulsa `Ctrl+C`.

</details>

> [!IMPORTANT]
> Los datos utilizados son sintéticos y tienen fines exclusivamente académicos. No sustituyen el criterio ni el diagnóstico de un profesional de la salud.

## Regresión lineal

Tasador de viviendas estructurado en dos servicios independientes: una interfaz web desarrollada en Django y una API en FastAPI que ejecuta el modelo predictivo. Recibe el área en metros cuadrados y estima el valor comercial en pesos colombianos (COP).

| | |
|---|---|
| **Tecnología** | Django, FastAPI, scikit-learn |
| **Despliegue** | Railway (servicios independientes para API y Frontend) |

### Enlaces de despliegue (Railway)

| Servicio | Descripción | Enlace |
|---|---|---|
| **Interfaz Web (Frontend - Django)** | Aplicación para ingresar el área en m² y calcular el valor estimado | [Abrir aplicación](https://computer-vision-api-production-1ab3a4ed.up.railway.app) |
| **API Predictiva (Backend - FastAPI)** | Documentación interactiva Swagger UI del modelo predictivo | [Documentación `/docs`](https://linear-regression-api-production.up.railway.app/docs) |

<details>
<summary>Ejecutar localmente</summary>

```powershell
# Terminal 1: Backend (API)
cd T3_machinelearning/ml_models/linear_regression/backend/model
uvicorn main:app --reload --port 8000

# Terminal 2: Frontend (Django)
cd T3_machinelearning/ml_models/linear_regression/frontend
python manage.py runserver
```

</details>

> [!NOTE]
> El valor calculado es una aproximación estadística y no reemplaza un avalúo inmobiliario profesional.

## Estructura del repositorio

```plaintext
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
│   │   ├── main.py                        # API FastAPI + OpenCV (Render)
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
```

## Autor

**Elián Mendoza Arango**  
Análisis y Desarrollo de Software — SENA
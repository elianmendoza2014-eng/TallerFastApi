from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
SAMPLE_IMAGE_PATH = BASE_DIR / "rostros.webp"

app = FastAPI(
    title="API Computer Vision - Detección Facial",
    description="Servicio FastAPI + OpenCV con clasificador Haar en cascada para detección de rostros.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))


def _detectar_rostros(imagen_bgr: np.ndarray):
    if face_cascade.empty():
        raise HTTPException(
            status_code=500,
            detail="No se pudo cargar el clasificador Haar (haarcascade_frontalface_default.xml).",
        )
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    rostros = face_cascade.detectMultiScale(
        gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )
    return rostros


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "servicio": "Computer Vision - Detección Facial",
        "clasificador_cargado": not face_cascade.empty(),
        "docs": "/docs",
    }


@app.get("/detect/sample")
def detectar_imagen_muestra():
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="Imagen de muestra rostros.webp no encontrada.")

    imagen = cv2.imread(str(SAMPLE_IMAGE_PATH))
    if imagen is None:
        raise HTTPException(status_code=500, detail="No se pudo leer la imagen de muestra.")

    rostros = _detectar_rostros(imagen)
    coordenadas = [
        {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        for (x, y, w, h) in rostros
    ]
    return {
        "imagen": SAMPLE_IMAGE_PATH.name,
        "rostros_detectados": len(coordenadas),
        "coordenadas": coordenadas,
    }


@app.post("/detect")
async def detectar_rostros_json(file: UploadFile = File(...)):
    contenido = await file.read()
    arreglo = np.frombuffer(contenido, np.uint8)
    imagen = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)

    if imagen is None:
        raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen válida.")

    rostros = _detectar_rostros(imagen)
    coordenadas = [
        {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
        for (x, y, w, h) in rostros
    ]
    return {
        "archivo": file.filename,
        "rostros_detectados": len(coordenadas),
        "coordenadas": coordenadas,
    }


@app.post("/detect/image")
async def detectar_rostros_imagen(file: UploadFile = File(...)):
    contenido = await file.read()
    arreglo = np.frombuffer(contenido, np.uint8)
    imagen = cv2.imdecode(arreglo, cv2.IMREAD_COLOR)

    if imagen is None:
        raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen válida.")

    rostros = _detectar_rostros(imagen)
    for (x, y, w, h) in rostros:
        cv2.rectangle(imagen, (x, y), (x + w, y + h), (255, 0, 0), 2)

    ok, buffer = cv2.imencode(".jpg", imagen)
    if not ok:
        raise HTTPException(status_code=500, detail="Error al codificar la imagen resultante.")

    return Response(content=buffer.tobytes(), media_type="image/jpeg")

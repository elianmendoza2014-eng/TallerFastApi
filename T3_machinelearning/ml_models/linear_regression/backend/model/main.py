from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="API Regresión Lineal - Viviendas")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model/linear_model.joblib"

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class AreaEntrada(BaseModel):
    AreaM2: float


@app.get("/")
def inicio():
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="No se encontró el modelo. Ejecuta train.py primero.",
        )
    return {"mensaje": "El modelo se inicializó correctamente"}


@app.post("/predict")
def predecir(datos: AreaEntrada):
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="El modelo no está cargado.",
        )

    x_new = np.array([[datos.AreaM2]])
    prediccion = float(model.predict(x_new)[0])

    return {
        "area_m2": datos.AreaM2,
        "valor_vivienda_cop": round(prediccion, 2),
        "valor_formateado": f"${prediccion:,.0f} COP",
    }
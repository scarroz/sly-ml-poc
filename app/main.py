from fastapi import FastAPI, HTTPException

from app.model_service import model_service
from app.schemas import PerfilFinancieroInput, PrediccionOutput

app = FastAPI(
    title="SLY - Motor Predictivo de Perfil Financiero",
    description="POC de clasificacion de perfil financiero usando "
                 "Random Forest / Gradient Boosting sobre FastAPI.",
    version="0.1.0-poc",
)


@app.get("/health", tags=["monitoreo"])
def health():
    return {"status": "ok", "modelo_cargado": model_service.modelo is not None}


@app.get("/model-info", tags=["monitoreo"])
def model_info():
    return {
        "tipo_modelo": type(model_service.modelo).__name__,
        "clases": list(model_service.label_encoder.classes_),
        "features_esperadas": model_service.feature_names,
    }


@app.post("/predict", response_model=PrediccionOutput, tags=["prediccion"])
def predict(datos: PerfilFinancieroInput):
    try:
        resultado = model_service.predecir(datos.model_dump())
        return resultado
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en prediccion: {str(e)}")

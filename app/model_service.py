from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).parent.parent / "models"


class ModelService:
    def __init__(self):
        try:
            self.modelo = joblib.load(MODELS_DIR / "modelo_perfil_financiero.joblib")
            self.label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
            self.feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
        except FileNotFoundError as e:
            raise RuntimeError(
                "No se encontraron los artefactos del modelo entrenado. "
                "Corre primero: python training/generate_dataset.py "
                "y python training/train_model.py"
            ) from e

    def predecir(self, datos: dict) -> dict:
        df = pd.DataFrame([datos])[self.feature_names]
        proba = self.modelo.predict_proba(df)[0]
        clases = self.label_encoder.classes_

        probabilidades = {clase: float(p) for clase, p in zip(clases, proba)}
        idx_max = proba.argmax()

        return {
            "perfil_predicho": clases[idx_max],
            "probabilidades": probabilidades,
            "confianza": float(proba[idx_max]),
        }


model_service = ModelService()

"""
Entrenamiento y comparacion de Random Forest vs Gradient Boosting
para clasificacion de perfil financiero (POC modelo predictivo SLY).

Guarda automaticamente el mejor modelo segun F1-macro en test,
junto con el LabelEncoder, los nombres de features y un reporte
de metricas en formato JSON para sustentacion.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).parent.parent
DATASET_PATH = BASE_DIR / "training" / "dataset_sly.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "ingreso_mensual", "pct_gasto_necesidades", "pct_gasto_deseos", "pct_ahorro",
    "frecuencia_registro_semanal", "tendencia_frecuencia", "racha_dias_activos",
    "num_metas_activas", "pct_metas_cumplidas", "volatilidad_gasto",
    "uso_credito_pct_ingreso"
]
TARGET = "perfil"


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro {DATASET_PATH}. Corre primero: "
            f"python training/generate_dataset.py"
        )

    df = pd.read_csv(DATASET_PATH)

    X = df[FEATURES]
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelos = {
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }

    resultados = {}
    for nombre, modelo in modelos.items():
        scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring="f1_macro")
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        reporte = classification_report(
            y_test, y_pred, target_names=le.classes_, output_dict=True
        )

        resultados[nombre] = {
            "cv_f1_macro_promedio": float(scores.mean()),
            "test_f1_macro": float(reporte["macro avg"]["f1-score"]),
            "modelo": modelo,
            "reporte_texto": classification_report(y_test, y_pred, target_names=le.classes_),
        }

        print(f"\n=== {nombre.upper()} ===")
        print(f"CV F1-macro: {scores.mean():.4f}")
        print(resultados[nombre]["reporte_texto"])
        print(confusion_matrix(y_test, y_pred))

    mejor = max(resultados, key=lambda k: resultados[k]["test_f1_macro"])
    print(f"\nMejor modelo seleccionado: {mejor}")

    joblib.dump(resultados[mejor]["modelo"], MODELS_DIR / "modelo_perfil_financiero.joblib")
    joblib.dump(le, MODELS_DIR / "label_encoder.joblib")
    joblib.dump(FEATURES, MODELS_DIR / "feature_names.joblib")

    with open(MODELS_DIR / "metricas_evaluacion.json", "w") as f:
        json.dump({
            "modelo_seleccionado": mejor,
            "comparacion": {
                nombre: {
                    "cv_f1_macro": r["cv_f1_macro_promedio"],
                    "test_f1_macro": r["test_f1_macro"],
                } for nombre, r in resultados.items()
            }
        }, f, indent=2, ensure_ascii=False)

    print(f"\nModelo, encoder, features y metricas guardados en: {MODELS_DIR}")


if __name__ == "__main__":
    main()

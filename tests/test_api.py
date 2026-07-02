from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

CASO_AHORRADOR = {
    "ingreso_mensual": 3000000, "pct_gasto_necesidades": 0.35,
    "pct_gasto_deseos": 0.1, "pct_ahorro": 0.55,
    "frecuencia_registro_semanal": 6, "tendencia_frecuencia": 1.2,
    "racha_dias_activos": 45, "num_metas_activas": 3,
    "pct_metas_cumplidas": 0.9, "volatilidad_gasto": 0.1,
    "uso_credito_pct_ingreso": 0.05
}

CASO_RIESGO = {
    "ingreso_mensual": 1200000, "pct_gasto_necesidades": 0.6,
    "pct_gasto_deseos": 0.35, "pct_ahorro": 0.05,
    "frecuencia_registro_semanal": 1, "tendencia_frecuencia": -1.5,
    "racha_dias_activos": 2, "num_metas_activas": 0,
    "pct_metas_cumplidas": 0.1, "volatilidad_gasto": 0.8,
    "uso_credito_pct_ingreso": 0.5
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["modelo_cargado"] is True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert len(response.json()["clases"]) == 4


def test_predict_ahorrador():
    response = client.post("/predict", json=CASO_AHORRADOR)
    assert response.status_code == 200
    data = response.json()
    assert data["perfil_predicho"] == "ahorrador_disciplinado"
    assert data["confianza"] > 0.4


def test_predict_riesgo():
    response = client.post("/predict", json=CASO_RIESGO)
    assert response.status_code == 200
    assert response.json()["perfil_predicho"] == "en_riesgo_financiero"


def test_predict_validacion_falla():
    caso_invalido = CASO_AHORRADOR.copy()
    caso_invalido["pct_ahorro"] = 1.5
    response = client.post("/predict", json=caso_invalido)
    assert response.status_code == 422


def test_suma_probabilidades():
    response = client.post("/predict", json=CASO_AHORRADOR)
    probas = response.json()["probabilidades"]
    assert abs(sum(probas.values()) - 1.0) < 0.01

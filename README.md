# SLY - POC Motor Predictivo de Perfil Financiero

POC del modelo de IA predictivo para SLY: clasifica el perfil financiero de un
usuario en 4 categorias (ahorrador_disciplinado, balanceado_en_progreso,
gastador_impulsivo, en_riesgo_financiero) usando Random Forest o Gradient
Boosting, servido con FastAPI.

## Requisitos

- Python 3.11+
- VS Code con la extension oficial de Python (ms-python.python)

## 1. Configurar entorno

Abre la carpeta del proyecto en VS Code (File > Open Folder) y en una
terminal integrada (Ctrl+ñ / Ctrl+`):

```bash
python3.11 -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Cuando VS Code detecte el venv, selecciona el interprete
`./venv/bin/python` en la esquina inferior derecha (o Ctrl+Shift+P >
"Python: Select Interpreter").

## 2. Generar dataset y entrenar el modelo

```bash
python training/generate_dataset.py
python training/train_model.py
```

Esto compara Random Forest vs Gradient Boosting con validacion cruzada,
selecciona el mejor por F1-macro, y guarda en `models/`:

- `modelo_perfil_financiero.joblib`
- `label_encoder.joblib`
- `feature_names.joblib`
- `metricas_evaluacion.json` (comparacion de ambos algoritmos)

## 3. Levantar la API

```bash
uvicorn app.main:app --reload --port 8000
```

O usa F5 en VS Code (configuracion "FastAPI: uvicorn" ya incluida en
`.vscode/launch.json`).

Swagger UI disponible en: http://127.0.0.1:8000/docs

## 4. Probar

**Opcion A - Swagger:** abre   http://127.0.0.1:8000/docs y usa "Try it out"
en `/health`, `/model-info` y `/predict`.

**Opcion B - REST Client:** instala la extension `humao.rest-client` en
VS Code y abre `requests.http`, luego clic en "Send Request" sobre cada
peticion.

**Opcion C - Tests automatizados:**

```bash
pytest tests/ -v
```

## Estructura del proyecto

```
sly-ml-poc/
├── app/
│   ├── main.py            # Endpoints FastAPI
│   ├── model_service.py   # Carga y logica de prediccion del modelo
│   └── schemas.py         # Schemas Pydantic de entrada/salida
├── training/
│   ├── generate_dataset.py
│   └── train_model.py
├── models/                 # Artefactos entrenados (.joblib) - se generan localmente
├── tests/
│   └── test_api.py
├── requests.http           # Peticiones de prueba para REST Client
└── requirements.txt
```

## Siguiente paso

Integrar este servicio como microservicio ML dentro de la arquitectura de
SLY (Spring Boot API Gateway -> FastAPI ML vía REST o Kafka), reemplazando
`generate_dataset.py` por una consulta real a los datos de Gastos/Metas en
PostgreSQL.

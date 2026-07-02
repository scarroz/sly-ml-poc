"""
Generador de dataset sintetico para el POC del modelo predictivo de SLY.
Simula comportamiento financiero de usuarios jovenes colombianos (18-27)
en base a las reglas de negocio definidas para los 4 perfiles.

Cuando existan datos reales provenientes del servicio de Gastos/Metas
(PostgreSQL en Azure), este script se reemplaza por una consulta real,
manteniendo el mismo esquema de columnas.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

OUTPUT_PATH = Path(__file__).parent / "dataset_sly.csv"


def generar_dataset(n: int = 5000) -> pd.DataFrame:
    filas = []
    for _ in range(n):
        ingreso_mensual = np.random.uniform(800_000, 8_000_000)
        pct_gasto_necesidades = np.random.uniform(0.2, 0.7)
        pct_gasto_deseos = np.random.uniform(0.05, 0.5)
        pct_ahorro = max(0.0, 1 - pct_gasto_necesidades - pct_gasto_deseos)

        frecuencia_registro_semanal = np.random.poisson(4)
        tendencia_frecuencia = np.random.normal(0, 1)
        racha_dias_activos = np.random.randint(0, 60)
        num_metas_activas = np.random.randint(0, 5)
        pct_metas_cumplidas = np.random.uniform(0, 1)
        volatilidad_gasto = np.random.uniform(0, 1)
        uso_credito_pct_ingreso = np.random.uniform(0, 0.6)

        score = (
            pct_ahorro * 3
            + pct_metas_cumplidas * 2
            + (frecuencia_registro_semanal / 7) * 1.5
            - volatilidad_gasto * 2
            - uso_credito_pct_ingreso * 2
        )

        if score > 2.5:
            perfil = "ahorrador_disciplinado"
        elif score > 1.2:
            perfil = "balanceado_en_progreso"
        elif score > 0:
            perfil = "gastador_impulsivo"
        else:
            perfil = "en_riesgo_financiero"

        filas.append([
            ingreso_mensual, pct_gasto_necesidades, pct_gasto_deseos, pct_ahorro,
            frecuencia_registro_semanal, tendencia_frecuencia, racha_dias_activos,
            num_metas_activas, pct_metas_cumplidas, volatilidad_gasto,
            uso_credito_pct_ingreso, perfil
        ])

    columnas = [
        "ingreso_mensual", "pct_gasto_necesidades", "pct_gasto_deseos", "pct_ahorro",
        "frecuencia_registro_semanal", "tendencia_frecuencia", "racha_dias_activos",
        "num_metas_activas", "pct_metas_cumplidas", "volatilidad_gasto",
        "uso_credito_pct_ingreso", "perfil"
    ]
    return pd.DataFrame(filas, columns=columnas)


if __name__ == "__main__":
    df = generar_dataset()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset generado en: {OUTPUT_PATH}")
    print(df["perfil"].value_counts())

from pydantic import BaseModel, Field


class PerfilFinancieroInput(BaseModel):
    ingreso_mensual: float = Field(..., gt=0, description="Ingreso mensual en COP")
    pct_gasto_necesidades: float = Field(..., ge=0, le=1)
    pct_gasto_deseos: float = Field(..., ge=0, le=1)
    pct_ahorro: float = Field(..., ge=0, le=1)
    frecuencia_registro_semanal: int = Field(..., ge=0, description="Registros de gasto por semana")
    tendencia_frecuencia: float = Field(..., description="Tendencia de frecuencia semanas 1-3")
    racha_dias_activos: int = Field(..., ge=0)
    num_metas_activas: int = Field(..., ge=0)
    pct_metas_cumplidas: float = Field(..., ge=0, le=1)
    volatilidad_gasto: float = Field(..., ge=0, le=1)
    uso_credito_pct_ingreso: float = Field(..., ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "ingreso_mensual": 2500000,
                "pct_gasto_necesidades": 0.4,
                "pct_gasto_deseos": 0.15,
                "pct_ahorro": 0.45,
                "frecuencia_registro_semanal": 5,
                "tendencia_frecuencia": 0.8,
                "racha_dias_activos": 21,
                "num_metas_activas": 2,
                "pct_metas_cumplidas": 0.7,
                "volatilidad_gasto": 0.2,
                "uso_credito_pct_ingreso": 0.1,
            }
        }
    }


class PrediccionOutput(BaseModel):
    perfil_predicho: str
    probabilidades: dict[str, float]
    confianza: float

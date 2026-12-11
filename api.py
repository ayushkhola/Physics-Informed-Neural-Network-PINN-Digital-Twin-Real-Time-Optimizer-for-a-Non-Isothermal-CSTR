from fastapi import FastAPI
from pydantic import BaseModel, Field
from model import pinn_predict_horizon, optimize_controls

app = FastAPI(title="CSTR PINN Digital Twin API", version="1.0")


class PredictRequest(BaseModel):
    ca_init: float = Field(0.5, ge=0.0, le=1.0)
    T_init: float = Field(350.0, ge=280.0, le=500.0)
    T0: float = Field(350.0, ge=300.0, le=420.0)
    q: float = Field(100.0, ge=50.0, le=150.0)
    Tc: float = Field(300.0, ge=270.0, le=340.0)
    horizon: float = Field(5.0, gt=0.0, le=10.0)


class OptimizeRequest(BaseModel):
    ca_init: float = Field(0.5, ge=0.0, le=1.0)
    T_init: float = Field(350.0, ge=280.0, le=500.0)
    T0: float = Field(350.0, ge=300.0, le=420.0)
    T_max: float = Field(395.0, ge=340.0, le=430.0)


@app.get("/")
def health():
    return {"status": "online", "service": "CSTR PINN Digital Twin"}


@app.post("/predict")
def predict(req: PredictRequest):
    t_grid, ca_pred, T_pred = pinn_predict_horizon(
        req.ca_init, req.T_init, req.T0, req.q, req.Tc, horizon=req.horizon
    )
    return {"time_min": t_grid, "CA_pred": ca_pred, "T_pred": T_pred}


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    return optimize_controls(req.ca_init, req.T_init, req.T0, T_max=req.T_max)

from fastapi import FastAPI
from triage import router as triage_router
from risk import router as risk_router

app = FastAPI(title="Aleena Care AI Engine V4 — Hybrid Healthcare Assistant")
app.include_router(triage_router)
app.include_router(risk_router)

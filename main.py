from fastapi import FastAPI
from triage import router as triage_router
from risk import router as risk_router
from report_analyzer import router as report_router
from image_screening import router as screening_router

app = FastAPI(title="Aleena Care AI Engine V4 - Hybrid Healthcare Assistant")
app.include_router(triage_router)
app.include_router(risk_router)
app.include_router(report_router)
app.include_router(screening_router)

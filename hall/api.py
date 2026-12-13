from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from . import store
app = FastAPI(title="HALL QUANT LAB",docs_url=None,redoc_url=None)
@app.get("/api/health")
def health():
    return {"status":"ok","mode":"paper"}
from . import data
@app.get("/api/datasets")
def datasets():
    return data.datasets()
@app.get("/api/bars/{identifier}")
def candles(identifier:str):
    m=data.manifest(identifier)
    return list(data.aggregate(data.bars(identifier),m["step"],m["step"]))[-500:]
if store.WEB.exists():
    app.mount("/",StaticFiles(directory=store.WEB,html=True))



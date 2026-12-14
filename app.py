from pathlib import Path
from contextlib import asynccontextmanager
import json,sqlite3,time,threading
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,FiniteFloat,ConfigDict
from model import FEATURES,drift

class Row(BaseModel):
    model_config=ConfigDict(extra='forbid')
    frequency:FiniteFloat=Field(gt=0,le=100000)
    angle:FiniteFloat=Field(ge=-90,le=90)
    chord:FiniteFloat=Field(gt=0,le=100)
    velocity:FiniteFloat=Field(gt=0,le=1000)
    thickness:FiniteFloat=Field(gt=0,le=10)
class Batch(BaseModel):
    model_config=ConfigDict(extra='forbid')
    rows:list[Row]=Field(min_length=1,max_length=256)
class Window(BaseModel):
    model_config=ConfigDict(extra='forbid')
    rows:list[Row]=Field(min_length=30,max_length=1000)

def create_app(bundle=None,log_path=None):
    @asynccontextmanager
    async def lifespan(app):
        if app.state.bundle is None:
            p=Path(__file__).parent/'artifacts/model.joblib'
            if p.exists():app.state.bundle=joblib.load(p)
        yield
    app=FastAPI(title='ModelWatch',version='0.1.0',lifespan=lifespan);app.state.bundle=bundle
    lock=threading.Lock()
    def ready():
        if app.state.bundle is None:raise HTTPException(503,'Train a trusted local model first')
        return app.state.bundle
    @app.get('/health')
    def health():return {'ready':app.state.bundle is not None,'version':'0.1.0'}
    @app.post('/predict')
    def predict(payload:Batch):
        b=ready();start=time.perf_counter()
        frame=pd.DataFrame([r.model_dump() for r in payload.rows],columns=FEATURES)
        predictions=b['model'].predict(frame).tolist();elapsed=1000*(time.perf_counter()-start)
        path=Path(log_path) if log_path else Path(__file__).parent/'artifacts/requests.sqlite'
        path.parent.mkdir(parents=True,exist_ok=True)
        with lock,sqlite3.connect(path) as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS requests (created REAL, rows INTEGER, elapsed_ms REAL, version TEXT)')
            conn.execute('INSERT INTO requests VALUES (?,?,?,?)',(time.time(),len(frame),elapsed,b['version']))
        return {'version':b['version'],'schema_hash':b['schema_hash'],'predictions_db':predictions,'elapsed_ms':elapsed}
    @app.post('/monitor')
    def monitor(payload:Window):
        b=ready();return drift(b['reference'],pd.DataFrame([r.model_dump() for r in payload.rows],columns=FEATURES).to_numpy())
    return app

app=create_app()

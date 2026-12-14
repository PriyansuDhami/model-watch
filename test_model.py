import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import create_app
from model import drift

class Model:
    def predict(self,x):return np.repeat(120.,len(x))

def row():return {'frequency':1000,'angle':5,'chord':.15,'velocity':40,'thickness':.01}

def test_api_version_and_no_raw_payload_in_logs(tmp_path):
    import sqlite3
    log=tmp_path/'log.sqlite'
    client=TestClient(create_app({'model':Model(),'version':'test','schema_hash':'abc'},log))
    response=client.post('/predict',json={'rows':[row()]})
    assert response.status_code==200 and response.json()['predictions_db']==[120.]
    with sqlite3.connect(log) as c:
        assert c.execute('SELECT rows FROM requests').fetchone()[0]==1
        assert 'frequency' not in [x[1] for x in c.execute('PRAGMA table_info(requests)')]

def test_invalid_and_oversized_requests_rejected():
    c=TestClient(create_app());bad=row();bad['frequency']=-1
    assert c.post('/predict',json={'rows':[bad]}).status_code==422
    assert c.post('/predict',json={'rows':[row()]*257}).status_code==422

def test_large_synthetic_shift_detected():
    rng=np.random.default_rng(42);ref=rng.normal(size=(500,5));cur=ref.copy();cur[:,0]+=5
    assert drift(ref,cur)['features']['frequency']['flag']
    assert not drift(ref,ref)['any_flag']

def test_small_window_rejected():
    with pytest.raises(ValueError):drift(np.ones((100,5)),np.ones((10,5)))

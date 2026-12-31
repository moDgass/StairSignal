"""Local motion inference for an already identified walking interval."""
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from data import COLUMNS
from features import extract
from prediction import explain_one, frozen, score

app = FastAPI(title="StairSignal", version="1.1.0", description=__doc__)


class Window(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    samples: list[tuple[float,float,float,float,float,float]] = Field(
        min_length=128,max_length=128,description="50 Hz rows of acceleration (g) then gyro (rad/s), XYZ each")
    sample_rate_hz: int = Field(ge=50,le=50)


@app.get("/health")
def health():
    config,_ = frozen()
    return dict(status="ready",sha256=config["sha256"],columns=COLUMNS,threshold=config["threshold"])


@app.post("/predict")
def infer(window: Window):
    x = np.asarray(window.samples)
    if not np.isfinite(x).all() or np.max(abs(x))>100 or x.std(axis=0).max()<1e-7:
        raise HTTPException(status_code=422,detail="Expected finite, nonconstant motion in g and rad/s")
    config,params = frozen()
    features = extract(x[None])
    value = float(score(features,config,params)[0])
    return dict(stairs_score=value, threshold=config["threshold"],
                classification="stairs" if value>=config["threshold"] else "level",
                model=config["sha256"], log_odds=explain_one(features[0],config,params))

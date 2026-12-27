"""Test a running container over HTTP. The proxy may accept connections before Uvicorn."""
from http.client import HTTPException
import json
from math import isclose
from pathlib import Path
import time
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8091"


def request(route, body=None):
    data = json.dumps(body).encode() if body else None
    req = Request(BASE+route, data=data, headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=4) as response:
        return json.load(response)


if __name__=="__main__":
    demo = json.loads(Path("site/classifier.json").read_text())
    deadline = time.monotonic()+45
    while True:
        try:
            metadata = request("/health")
            break
        except (OSError, HTTPException):
            if time.monotonic()>=deadline:
                raise
            time.sleep(1)
    assert metadata["sha256"]==demo["sha256"]
    for example,label in zip(demo["examples"],["level","stairs","stairs"],strict=True):
        result = request("/predict",{"samples":example["values"],"sample_rate_hz":50})
        assert result["classification"]==label
        assert result["model"]==demo["sha256"] and isclose(result["threshold"],demo["threshold"])
    print("Container served health status and correctly scored the three reference windows.")

"""Export the frozen linear classifier and three credited training examples for local inference."""
import json
import numpy as np

from data import COLUMNS, ROOT, load
from features import extract
from prediction import frozen, decision


def main():
    config, params = frozen()
    if config["kind"]!="linear" or config["features"]!=279:
        raise ValueError("The browser implementation requires the released linear model")
    public = {k:config[k] for k in ("threshold","slope","offset","bias","sha256")}
    public.update({k:v.tolist() for k,v in params.items()})
    public["columns"] = COLUMNS
    inputs,classes,_,_ = load("train")
    # The first example of each class, with no participant identifier.
    public["examples"] = []
    for index, name in enumerate(["Level walking","Climbing stairs","Descending stairs"],1):
        values = inputs[np.flatnonzero(classes==index)[0]]
        margin = decision(extract(values[None]),config,params)[0]
        public["examples"].append(dict(name=name,values=values.tolist(),margin=float(margin)))
    (ROOT/"site"/"classifier.json").write_text(json.dumps(public,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

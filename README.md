# StairSignal | Detecting stair travel from phone sensors

[Try the interactive classifier](https://modgass.github.io/StairSignal/) · [Frozen test results](site/test.json) · [Sensitivity checks](site/audit.json) · [Development results](site/development.json)

**Can 2.56 seconds of walking data distinguish level ground from stairs for a person the model has never seen?** StairSignal uses acceleration and angular velocity from a phone worn at the waist. The demo computes all 279 features in your browser. Pick a recording, rotate the sensor axes or open a compatible CSV. Files stay on your device.

The target combines walking upstairs and downstairs. The comparison class is level walking. Sitting, standing and lying down are excluded so the model has to distinguish two types of motion. Use only windows already known to contain walking.

## Does a waist model work in a pocket?

[Try front-pocket mode](https://modgass.github.io/StairSignal/?placement=pocket) · [Paired evaluation](site/transfer.json) · [Reproduce the study](pocket.py)

On the **same 1,179 front-pocket windows** from six unseen people, the original model missed 429 of 525 stair windows. A second classifier trained on 18 other pocket users missed 75. Select the placement to load its model and examples. The local API accepts `"placement": "pocket"` in the JSON request. Omitting it keeps the original waist model.

| Model on pocket recordings | ROC-AUC | Balanced accuracy | Stair recall | Specificity |
|---|---:|---:|---:|---:|
| Frozen UCI waist model | 0.534 | 50.50% | 18.29% | 82.72% |
| MotionSense pocket model | **0.972** | **92.02%** | **85.71%** | **98.32%** |

The pocket classifier caught 93.8% of upstairs windows and 75.6% of downstairs windows. Its participant bootstrap 95% interval for AUC is 0.958–0.987. Six volunteers give limited information about new users. The device, people and preprocessing also changed between studies. This comparison measures transfer across protocols and cannot isolate placement.

Run `python pocket.py` to verify the archive and rebuild both pocket artifacts. [MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) by Mohammad Malekzadeh and colleagues supplies 216 walking and stair trials from 24 participants, recorded at 50 Hz. [License](site/motionsense-license.txt). The script adds gravity to user acceleration, pairs it with rotation rate and cuts non-overlapping 128-sample windows separately within each trial. It drops incomplete tails and rejects gaps. Only three short training examples accompany the weights.

Every fourth participant by ID is reserved for testing. The remaining 18 supply all model fitting, scaling, grouped out-of-fold score calibration and threshold selection. The fixed logistic model uses 98 measurements of the norms of the two vectors, vertical and horizontal acceleration, and correlations between those signals. A common rigid rotation of the axes preserves them. Unused inputs in the shared 279-feature layout have zero coefficients. Test and training recordings are checked for exact overlap.

## Inspect one prediction

Open **What moved this score?** to see five signed contributions. These sum with the fitted intercept to the calibrated log odds of stairs. Positive values push toward stairs, negative values toward level walking. Change the tilt to see which features respond to phone orientation. Each bar combines standardized inputs and their fitted linear coefficients. Correlated measurements can offset one another.

The same breakdown appears in `POST /predict` under `log_odds.intercept` and `log_odds.groups`. Applying the logistic function to their sum recovers `stairs_score`. Python and browser tests verify the calculation against the frozen model. No sensor data is sent by the browser demo.

## Waist model evaluation

| Metric | Participant-disjoint test |
|---|---:|
| ROC-AUC | **0.999975** |
| Accuracy | 99.71% |
| Balanced accuracy | 99.73% |
| Stair recall | 99.66% |
| Level-walking specificity | 99.80% |
| Precision for stairs | 99.89% |
| Test set | 1,387 windows from 9 people |

| Recorded activity | Predicted level | Predicted stairs |
|---|---:|---:|
| Level walking | 495 | 1 |
| Stairs | 3 | 888 |

The model correctly classified 1,383 windows at a fixed threshold of 0.362012. ROC-AUC measures how well scores rank the two groups across thresholds. The independent [pairwise check](audit.py) found 11 reversed rankings in 441,936 stair–level pairs and no ties. That agrees with scikit-learn's AUC to floating-point precision.

**How far do these results travel?** The study used one phone model, a fixed placement and a controlled protocol. Windows overlap by 50%. There are only nine independent people in the holdout. A 3,000-resample participant bootstrap gave a 95% interval of 0.999921–1.000000 within this test set. That interval cannot capture new devices, populations, movement types or free-living conditions.

As an exploratory check, rotating both measured vectors by +45° about the Y axis reduced accuracy to **95.39%** and recall to **93.38%**. This mathematical perturbation does not recreate carrying a phone in a pocket or using another device. No health outcomes, safety risk or clinical decisions are inferred.

## Waist model training and leakage controls

1. Verify both archive checksums. Load the original UCI training split. Among its 21 participants, keep the 3,285 walking windows. The evaluation script separately opens the test split.
2. Build each row from that window alone. Features include acceleration and rotation magnitudes, a local gravity projection, quantiles, derivatives, spectral power, autocorrelation and cross-axis correlation. Subject IDs, activity labels, recording order and UCI’s precomputed feature table are excluded.
3. Fit scaling inside each of five participant-grouped folds. Rank four candidates by mean within-participant ROC-AUC on held-out folds. Each person gets equal influence on model selection.

| Candidate | Mean participant AUC | Pooled development AUC |
|---|---:|---:|
| Logistic regression on four magnitude features | 0.89378 | 0.84613 |
| Logistic regression on motion features | **0.99996** | 0.99782 |
| RBF support vector machine, C=1 | 0.99894 | **0.99807** |
| RBF support vector machine, C=10 | 0.99893 | 0.99801 |

4. Fit a logistic score transform on out-of-fold training margins. Choose the threshold maximizing training balanced accuracy. The calibration and threshold use the same development scores, so the threshold lab is for exploration. Refit the selected pipeline on training participants and verify its numeric export matches the original estimator. The [pre-evaluation commit](https://github.com/moDgass/StairSignal/commit/a43e440) freezes this model and operating point.
5. Evaluate on nine untouched participants. Reject participant or exact-window overlap before scoring. The subsequent audit also checks for identical half-windows across splits, verifies row-order invariance and simulates sensor tilt. It never retrains the classifier.

## Run the demo and API

Python 3.13 or 3.14 and Node 22+ are recommended. The checked-in model and examples suffice for the tests and demo.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
node --test model.test.js
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

Open [the local demo](http://127.0.0.1:8080). Start the API in a separate terminal from the project root.

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log
```

The [local API reference](http://127.0.0.1:8000/docs) includes GET /health and POST /predict. Send 128 six-channel samples at 50 Hz, with total acceleration in g and angular velocity in radians per second. Channels are ordered X, Y, Z for acceleration followed by X, Y, Z for rotation. Use the study's units, orientation and preprocessing. The app checks shape and numeric validity. It cannot determine whether a recording actually contains walking.

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

sample = json.loads(Path("site/classifier.json").read_text())["examples"][1]["values"]
body = json.dumps({"samples": sample, "sample_rate_hz": 50}).encode()
request = Request("http://127.0.0.1:8000/predict", data=body, headers={"Content-Type": "application/json"})
print(json.load(urlopen(request, timeout=10)))
```

To run the same API in a local container, use `docker build -t stairsignal .` followed by `docker run --rm -p 127.0.0.1:8000:8000 stairsignal`. The browser demo runs independently of the server. CI tests feature parity between JavaScript and Python, checks the API and starts the container before publishing.

## Reproduce the study

```sh
python train.py
python evaluate.py
python audit.py
python export_demo.py
```

The first step downloads the pinned UCI archives to the ignored .cache directory. These commands regenerate the numeric model, aggregate results and browser examples. Training and evaluation are separate commands. If a different estimator wins on another environment, the linear browser exporter stops instead of silently switching model types.

## Data and attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This project selects walking windows, combines both stair labels, derives new features and aggregates predictions. The browser examples contain the first training window of each walking class, rearranged into six-channel rows without participant identifiers. Examples illustrate the interface and do not count toward test performance. The original authors and UCI do not endorse this project.

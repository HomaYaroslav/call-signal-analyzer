import sys
import pandas as pd

EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]

def scores(y, p):
    tp = ((y == 1) & (p == 1)).sum()
    fp = ((y == 0) & (p == 1)).sum()
    fn = ((y == 1) & (p == 0)).sum()
    tn = ((y == 0) & (p == 0)).sum()
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    fpr = fp / (fp + tn) if fp + tn else 0
    return [round(prec, 2), round(rec, 2), round(f1, 2), round(fpr, 2)]

if len(sys.argv) > 2:
    truth = pd.read_csv(sys.argv[1])
    pred = pd.read_csv(sys.argv[2])
else:
    truth = pd.DataFrame({"file": ["a", "b", "c", "d"], "overlap": [1, 0, 1, 0], "raised_voice": [0, 0, 1, 1]})
    pred = pd.DataFrame({"file": ["a", "b", "c", "d"], "overlap": [1, 0, 0, 1], "raised_voice": [0, 0, 1, 1]})

data = truth.merge(pred, on="file", suffixes=("_t", "_p"))
rows = []
for e in EVENTS:
    if e + "_t" in data.columns:
        rows.append([e] + scores(data[e + "_t"], data[e + "_p"]))
print(pd.DataFrame(rows, columns=["event", "precision", "recall", "f1", "fpr"]).to_string(index=False))
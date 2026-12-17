import json
from statistics import median
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]

def db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)

def features(name):
    r = json.load(open("data/results/" + name + ".json", encoding="utf-8"))
    audio, sr = sf.read("data/clips/" + name)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    turns = sorted(r["turns"], key=lambda t: t["start"])
    ov_time, n_cut = 0.0, 0
    for i, a in enumerate(turns):
        for b in turns[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if a["speaker"] == b["speaker"]:
                continue
            d = min(a["end"], b["end"]) - b["start"]
            if d > 0:
                ov_time += d
                if b["end"] > a["end"]:
                    n_cut += 1
    words = r["words"]
    gaps = [w2["start"] - w1["end"] for w1, w2 in zip(words, words[1:])]
    rates, dbs = [], []
    for s in r["transcript"]:
        d = s["end"] - s["start"]
        n = len(s["text"].split())
        if d >= 1 and n >= 3:
            rates.append(n / d)
            dbs.append(db(audio[int(s["start"] * sr):int(s["end"] * sr)]))
    rate_ratio = max(rates) / median(rates) if rates else 1.0
    loud = max(dbs) - median(dbs) if dbs else 0.0
    return [ov_time, n_cut, max(gaps or [0.0]), rate_ratio, loud, max(rates or [0.0]), len(words)]

def prf(y, p):
    tp = ((y == 1) & (p == 1)).sum()
    fp = ((y == 0) & (p == 1)).sum()
    fn = ((y == 1) & (p == 0)).sum()
    tn = ((y == 0) & (p == 0)).sum()
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    fpr = fp / (fp + tn) if fp + tn else 0
    return round(f1, 2), round(fpr, 2)

labels = pd.read_csv("data/labels.csv")
rules = pd.read_csv("data/preds.csv").set_index("file").loc[labels["file"]]
w = labels["file"].str.extract(r"w(\d+)_")[0].astype(int).values
train, test = w <= 2, w >= 3
X = np.array([features(f) for f in labels["file"]])

rows = []
for e in EVENTS:
    y = labels[e].values
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    model.fit(X[train], y[train])
    pred = model.predict(X[test])
    prob = model.predict_proba(X[test])[:, 1]
    auc = round(roc_auc_score(y[test], prob), 2) if len(set(y[test])) > 1 else float("nan")
    rf1, rfpr = prf(y[test], rules[e].values[test])
    cf1, cfpr = prf(y[test], pred)
    rows.append([e, rf1, rfpr, cf1, cfpr, auc])

print(pd.DataFrame(rows, columns=["event", "rules_f1", "rules_fpr", "clf_f1", "clf_fpr", "clf_auroc"]).to_string(index=False))
print("train clips:", int(train.sum()), "test clips:", int(test.sum()))
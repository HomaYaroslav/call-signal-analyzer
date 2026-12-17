import csv, json, math, os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
EVENTS = ["overlap", "interruption", "long_silence", "fast_speech", "raised_voice"]

def to16k(x, sr):
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    return x.astype("float32")

def seq(utts, gaps, spks):
    items, t = [], 0.0
    for u, g, s in zip(utts, gaps, spks):
        t += g
        items.append((t, u, s))
        t += len(u) / SR
    return items

def mix(items):
    n = max(int((t + len(u) / SR) * SR) for t, u, s in items) + 1
    out = np.zeros(n, dtype="float32")
    for t, u, s in items:
        i = int(t * SR)
        out[i:i + len(u)] += u
    return out * (0.9 / np.abs(out).max())

data = json.load(open("out_2spk.json", encoding="utf-8"))
x, sr = sf.read("test.wav", dtype="float32")
x = to16k(x, sr)
segs = data["transcript"]
os.makedirs("data/clips", exist_ok=True)
os.makedirs("data/ref_turns", exist_ok=True)
rows = []

def save(name, items, labels):
    sf.write("data/clips/" + name + ".wav", mix(items), SR)
    ref = [{"start": round(t, 2), "end": round(t + len(u) / SR, 2), "speaker": s} for t, u, s in items]
    json.dump(ref, open("data/ref_turns/" + name + ".json", "w"))
    rows.append([name + ".wav"] + [labels.get(e, 0) for e in EVENTS])

for i in range(len(segs) - 4):
    group = segs[i:i + 5]
    if any(s["end"] - s["start"] < 3.2 for s in group):
        continue
    U = []
    for s in group:
        a = int(max(s["start"] - 0.05, 0) * SR)
        b = int((s["start"] + min(s["end"] - s["start"], 4.0)) * SR)
        U.append(x[a:b])
    G = [0, 0.6, 0.6, 0.6, 0.6]
    SP = ["A" if (i + k) % 2 == 0 else "B" for k in range(5)]

    save(f"w{i}_normal", seq(U, G, SP), {})
    save(f"w{i}_silence", seq(U, [0, 0.6, 3.0, 0.6, 0.6], SP), {"long_silence": 1})

    items = seq(U, G, SP)
    items.append((items[2][0] + 0.5, U[1][:int(1.2 * SR)], SP[1]))
    save(f"w{i}_overlap", items, {"overlap": 1})

    V = list(U)
    V[2] = U[2][:int(3.0 * SR)]
    save(f"w{i}_interrupt", seq(V, [0, 0.6, 0.6, -1.0, 0.6], SP), {"overlap": 1, "interruption": 1})

    F = list(U)
    F[4] = resample_poly(U[4], 5, 8).astype("float32")
    save(f"w{i}_fast", seq(F, G, SP), {"fast_speech": 1})

    L = list(U)
    L[4] = U[4] * 4.0
    save(f"w{i}_loud", seq(L, G, SP), {"raised_voice": 1})

with open("data/labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file"] + EVENTS)
    w.writerows(rows)
print(len(rows), "clips")
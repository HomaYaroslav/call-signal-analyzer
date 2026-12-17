import json, os
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

def ann(turns):
    a = Annotation()
    for i, t in enumerate(turns):
        if t["end"] > t["start"]:
            a[Segment(t["start"], t["end"]), i] = t["speaker"]
    return a

def new():
    return DiarizationErrorRate(collar=0.25)

sets = {"clean": "data/results", "phone": "data/results_phone"}
for setname, folder in sets.items():
    metrics = {}
    for f in sorted(os.listdir("data/clips")):
        kind = f[:-4].split("_")[1]
        ref = json.load(open("data/ref_turns/" + f[:-4] + ".json", encoding="utf-8"))
        hyp = json.load(open(folder + "/" + f + ".json", encoding="utf-8"))["turns"]
        for key in ("all", kind):
            metrics.setdefault(key, new())(ann(ref), ann(hyp))
    print(setname, {k: round(abs(m), 3) for k, m in metrics.items()})

full = json.load(open("out_2spk.json", encoding="utf-8"))
labels = [s["speaker"] for s in full["transcript"]]
ok = all(a != b for a, b in zip(labels, labels[1:]))
print("full dialog replicas:", len(labels), "alternating:", ok)
ref = [{"start": s["start"], "end": s["end"], "speaker": "A" if i % 2 == 0 else "B"}
       for i, s in enumerate(full["transcript"])]
auto = json.load(open("out.json", encoding="utf-8"))["turns"]
print("full dialog DER, auto speaker count:", round(abs(new()(ann(ref), ann(auto))), 3))
print("full dialog DER, num_speakers=2:", round(abs(new()(ann(ref), ann(full["turns"]))), 3))
import json

d = json.load(open("out_2spk.json", encoding="utf-8"))
open("data/hyp.txt", "w", encoding="utf-8").write(" ".join(s["text"] for s in d["transcript"]))
print("saved data/hyp.txt")
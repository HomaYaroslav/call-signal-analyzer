import sys
import jiwer

def clean(t):
    for ch in ",.?!-":
        t = t.replace(ch, "")
    return " ".join(t.lower().split())

if len(sys.argv) > 2:
    ref = open(sys.argv[1], encoding="utf-8").read()
    hyp = open(sys.argv[2], encoding="utf-8").read()
else:
    ref = "Добрий день, чим можу вам допомогти?"
    hyp = "добрий день чого можу вам помогти"

print("WER:", round(jiwer.wer(clean(ref), clean(hyp)), 3))
print("CER:", round(jiwer.cer(clean(ref), clean(hyp)), 3))
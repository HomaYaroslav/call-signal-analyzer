import os
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

os.makedirs("data/clips_phone", exist_ok=True)
rng = np.random.default_rng(0)
mu = 255
for f in sorted(os.listdir("data/clips")):
    x, sr = sf.read("data/clips/" + f, dtype="float32")
    x = np.clip(resample_poly(x, 1, 2), -1, 1)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    y = np.round(y * 127) / 127
    x = np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu
    x = x + rng.normal(0, 0.003, len(x))
    x = resample_poly(x, 2, 1)
    sf.write("data/clips_phone/" + f, x.astype("float32"), 16000)
print("done")
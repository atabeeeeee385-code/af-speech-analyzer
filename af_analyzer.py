"""A vs F speech analyzer.
Compares a voiced sound (A, "aaa") with an unvoiced one (F, "fff") using
short-time energy, zero-crossing rate (ZCR) and a spectrogram.

Usage:
  python af_analyzer.py                      # demo with synthetic sounds
  python af_analyzer.py A.wav F.wav          # your own recordings (WAV)
  python af_analyzer.py --record             # record from mic (pip install sounddevice)
Needs: numpy, scipy, matplotlib
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

FRAME, HOP = 0.025, 0.010  # seconds


def load(path):
    sr, y = wavfile.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    if np.abs(y).max() > 0:
        y /= np.abs(y).max()
    return y, sr


def frames(y, sr):
    n, h = int(FRAME * sr), int(HOP * sr)
    count = 1 + max(0, (len(y) - n) // h)
    idx = np.arange(n)[None, :] + h * np.arange(count)[:, None]
    return y[idx] * np.hanning(n)


def features(y, sr):
    f = frames(y, sr)
    energy = np.sqrt((f ** 2).mean(axis=1))                       # RMS per frame
    raw = frames_raw(y, sr)
    zcr = (np.abs(np.diff(np.sign(raw), axis=1)) > 0).mean(axis=1)  # crossings per sample
    t = np.arange(len(energy)) * HOP
    return t, energy, zcr


def frames_raw(y, sr):
    n, h = int(FRAME * sr), int(HOP * sr)
    count = 1 + max(0, (len(y) - n) // h)
    idx = np.arange(n)[None, :] + h * np.arange(count)[:, None]
    return y[idx]


def trim_active(y, sr):
    """Keep the loud part of the recording (drop leading/trailing silence)."""
    _, e, _ = features(y, sr)
    keep = np.where(e > 0.1 * e.max())[0]
    if len(keep) == 0:
        return y
    a, b = keep[0] * int(HOP * sr), keep[-1] * int(HOP * sr) + int(FRAME * sr)
    return y[a:b]


def summarize(y, sr):
    y = trim_active(y, sr)
    t, e, z = features(y, sr)
    active = e > 0.2 * e.max()
    return {"energy": float(e[active].mean()), "zcr": float(z[active].mean()), "y": y}


def classify(zcr):
    # Rule of thumb: voiced speech has low ZCR (<~0.1), noisy fricatives have high ZCR.
    return "voiced" if zcr < 0.1 else "unvoiced"


def plot(a, f, sr_a, sr_f, out="result.png"):
    fig, ax = plt.subplots(3, 2, figsize=(11, 9))
    for col, (name, d, sr) in enumerate([("A (aaa)", a, sr_a), ("F (fff)", f, sr_f)]):
        y = d["y"]
        t, e, z = features(y, sr)
        ax[0, col].specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
        ax[0, col].set_title(f"{name} spectrogram")
        ax[0, col].set_ylabel("Hz")
        ax[1, col].plot(t, e)
        ax[1, col].set_title(f"Energy (mean {d['energy']:.3f})")
        ax[1, col].set_ylim(0, 0.6)
        ax[2, col].plot(t, z, color="tab:red")
        ax[2, col].set_title(f"ZCR (mean {d['zcr']:.3f}) -> {classify(d['zcr'])}")
        ax[2, col].set_ylim(0, 0.8)
        ax[2, col].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("saved", out)


def synth(kind, sr=16000, dur=2.0, seed=0):
    t = np.arange(int(sr * dur)) / sr
    if kind == "A":   # harmonic buzz at 120 Hz with vowel-like formants
        y = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 30))
        sos = signal.butter(2, [600, 1000], "band", fs=sr, output="sos")
        y = y + 0.5 * signal.sosfilt(sos, y)
        y = signal.sosfilt(signal.butter(4, 3500, "low", fs=sr, output="sos"), y)
    else:             # F: high-passed noise, quieter
        rng = np.random.default_rng(seed)
        y = signal.sosfilt(signal.butter(4, 2500, "high", fs=sr, output="sos"), rng.normal(size=len(t)))
        y *= 0.35
    return y / np.abs(y).max() * (0.9 if kind == "A" else 0.4), sr


def record(seconds=2, sr=16000):
    import sounddevice as sd
    out = []
    for name in ("A (aaa)", "F (fff)"):
        input(f"Press Enter then say {name} for {seconds}s... ")
        y = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float64")
        sd.wait()
        out.append((y[:, 0] / (np.abs(y).max() or 1), sr))
    return out


def main():
    args = sys.argv[1:]
    if args == ["--record"]:
        (ya, sa), (yf, sf) = record()
    elif len(args) == 2:
        (ya, sa), (yf, sf) = load(args[0]), load(args[1])
    else:
        print("Demo mode: synthetic sounds")
        (ya, sa), (yf, sf) = synth("A"), synth("F")
    a, f = summarize(ya, sa), summarize(yf, sf)
    print(f"A: energy={a['energy']:.3f} zcr={a['zcr']:.3f} -> {classify(a['zcr'])}")
    print(f"F: energy={f['energy']:.3f} zcr={f['zcr']:.3f} -> {classify(f['zcr'])}")
    plot(a, f, sa, sf)


if __name__ == "__main__":
    main()

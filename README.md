# A vs F Speech Analyzer

Small Python tool that compares a voiced sound (A, "aaa") with an unvoiced sound (F, "fff") using:
- Spectrogram
- Short-time energy (RMS, 25 ms frames, 10 ms hop)
- Zero-crossing rate (ZCR)

Voiced sounds (vocal cords vibrate) have high energy, low ZCR and clear harmonic lines.
Unvoiced fricatives like F are noise: lower energy, high ZCR, energy spread at high frequencies.

## Run
    pip install numpy scipy matplotlib
    python af_analyzer.py                  # demo with synthetic sounds
    python af_analyzer.py A.wav F.wav      # your recordings (WAV)
    python af_analyzer.py --record         # mic (pip install sounddevice)

Output: printed numbers and `result.png`.

## Notes
- Classifier is one rule (ZCR < 0.1 = voiced). Fine for clean, isolated sounds, not for real speech.
- The sample image comes from synthetic audio. Test with your own voice and check the numbers.
- Only WAV input. Convert other formats first.

#!/usr/bin/env python3
"""Transcribe a 16 kHz mono WAV (ffmpeg -ac 1 -ar 16000) to word-level JSON with faster-whisper (CPU, int8)."""
import sys, json
from faster_whisper import WhisperModel
src, out = sys.argv[1], sys.argv[2]
model = WhisperModel(sys.argv[3] if len(sys.argv) > 3 else "base.en", device="cpu", compute_type="int8", cpu_threads=2)
import wave, numpy as np
wf = wave.open(src); audio = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768.0
segs, info = model.transcribe(audio, word_timestamps=True, vad_filter=True, beam_size=1)
words = []
for s in segs:
    for w in s.words:
        words.append({"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 2)})
    print(f"{s.end:7.1f}s", s.text[:80], flush=True)
json.dump({"duration": info.duration, "language": info.language, "words": words}, open(out, "w"))

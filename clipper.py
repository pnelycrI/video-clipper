#!/usr/bin/env python3
"""Video clipper: pick highlight moments from a word-level transcript, cut them
at sentence boundaries, crop to 9:16 / 1:1 / 16:9 around the speaker's face
and burn phone-readable captions. Writes the clips plus report.json and report.md.

Usage:
  python3 clipper.py SOURCE.mp4 WORDS.json OUTDIR --clips 3 --formats 9x16,1x1 [--captions]
         [--heatmap heatmap.json]   # YouTube "most replayed" data, if available

Selection modes:
  - retention:        when --heatmap is given, windows are centred on the
                      most-replayed peaks and snapped to sentence boundaries.
  - content analysis: otherwise. Windows of 20-60 s made of whole sentences,
                      scored on hook, self-containment, payoff, vocal energy
                      and topic salience.
"""
import argparse, json, math, os, re, subprocess, wave, collections
import numpy as np

FFMPEG = "ffmpeg"
WEAK_OPENERS = {"and", "but", "so", "this", "that", "it", "they", "these", "those", "which", "because", "or", "he", "she"}
HOOK_WORDS = {"why", "how", "what", "never", "always", "first", "only", "greatest", "best", "worst",
              "secret", "mistake", "truth", "because", "imagine", "choose", "must", "will", "not"}
STOP = set("the a an of to and in is it that for on we with as be this are was by at or from have has not but our "
           "which will its their they he she you i us all can so if there been one were would more what".split())


def sentences(words, gap=0.7):
    """Group words into sentences: break on terminal punctuation or a long pause."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end_punct = re.search(r"[.!?]['\"]?$", w["w"].strip())
        pause = nxt is not None and nxt["s"] - w["e"] >= gap
        if end_punct or pause or nxt is None:
            out.append({"s": cur[0]["s"], "e": cur[-1]["e"], "text": "".join(x["w"] for x in cur).strip(), "words": cur})
            cur = []
    return out


def rms_track(wav_path, hop=0.5):
    wf = wave.open(wav_path)
    sr = wf.getframerate()
    a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32)
    if wf.getnchannels() > 1:
        a = a.reshape(-1, wf.getnchannels()).mean(1)
    n = int(sr * hop)
    frames = a[: len(a) // n * n].reshape(-1, n)
    return np.sqrt((frames ** 2).mean(1) + 1e-9), hop


def window_energy(rms, hop, s, e):
    seg = rms[int(s / hop): max(int(s / hop) + 1, int(e / hop))]
    return float(seg.mean()) if len(seg) else 0.0


def tokens(t):
    return [x for x in re.findall(r"[a-z']+", t.lower()) if x not in STOP and len(x) > 2]


def candidates(sents, lo=20, hi=60):
    for i in range(len(sents)):
        for j in range(i, len(sents)):
            d = sents[j]["e"] - sents[i]["s"]
            if d > hi:
                break
            if d >= lo:
                yield i, j


def score_window(sents, i, j, rms, hop, gmean, df, nsent):
    first = sents[i]["text"]
    last = sents[j]["text"]
    body = " ".join(s["text"] for s in sents[i:j + 1])
    fw = (re.findall(r"[a-zA-Z']+", first) or [""])[0].lower()
    reasons = []
    sc = 0.0
    # hook in the first sentence
    hook = sum(1 for t in re.findall(r"[a-z']+", first.lower()) if t in HOOK_WORDS) + (2 if "?" in first else 0) + (1 if re.search(r"\d", first) else 0)
    sc += min(hook, 4) * 0.6
    if hook >= 2:
        reasons.append("strong opening line")
    # self-contained start
    if fw in WEAK_OPENERS:
        sc -= 1.5
    else:
        sc += 0.5
    # payoff: ends on a complete, emphatic sentence
    if re.search(r"[.!]$", last.strip()):
        sc += 0.5
    # vocal energy relative to the whole talk
    en = window_energy(rms, hop, sents[i]["s"], sents[j]["e"]) / gmean
    sc += (en - 1.0) * 3
    if en > 1.1:
        reasons.append(f"delivery energy {en:.2f}x the talk average")
    # topic salience: distinctive words (tf-idf against all sentences)
    tf = collections.Counter(tokens(body))
    sal = sum(c * math.log(nsent / (1 + df[t])) for t, c in tf.items()) / max(1, sum(tf.values()))
    sc += sal * 0.4
    top = [t for t, _ in sorted(tf.items(), key=lambda kv: -kv[1] * math.log(nsent / (1 + df[kv[0]])))[:3]]
    # applause / pause after the window (crowd reaction is a highlight signal)
    nxt = sents[j + 1]["s"] if j + 1 < len(sents) else sents[j]["e"]
    if nxt - sents[j]["e"] > 2.5:
        sc += 1.0
        reasons.append(f"{nxt - sents[j]['e']:.0f} s pause/reaction right after the line")
    dur = sents[j]["e"] - sents[i]["s"]
    sc -= abs(dur - 35) / 40  # mild preference for ~35 s
    return sc, reasons, top


def pick(sents, wav, n, heatmap=None):
    rms, hop = rms_track(wav)
    gmean = float(rms.mean())
    df = collections.Counter()
    for s in sents:
        df.update(set(tokens(s["text"])))
    scored = []
    peaks = []
    if heatmap:
        peaks = sorted(heatmap, key=lambda h: -h["value"])[: n * 3]
    for i, j in candidates(sents):
        # hard rule: never end mid-sentence, never start mid-sentence
        if not re.search(r"[.!?]['\"]?$", sents[j]["text"]):
            continue
        if i > 0 and not re.search(r"[.!?]['\"]?$", sents[i - 1]["text"]):
            continue
        sc, rs, top = score_window(sents, i, j, rms, hop, gmean, df, len(sents))
        if peaks:
            mid = (sents[i]["s"] + sents[j]["e"]) / 2
            best = max(peaks, key=lambda p: p["value"] - abs(mid - (p["start_time"] + p["end_time"]) / 2) / 30)
            if sents[i]["s"] <= (best["start_time"] + best["end_time"]) / 2 <= sents[j]["e"]:
                sc += 5 * best["value"]
                rs = [f"covers a most-replayed peak ({best['value']:.2f})"] + rs
        scored.append((sc, i, j, rs, top))
    scored.sort(key=lambda x: -x[0])
    chosen = []
    for sc, i, j, rs, top in scored:
        if all(j < ci or i > cj for _, ci, cj, _, _ in chosen):
            chosen.append((sc, i, j, rs, top))
        if len(chosen) == n:
            break
    return sorted(chosen, key=lambda c: sents[c[1]]["s"])


def ass_time(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def write_ass(words, t0, path, W, H):
    """Captions: 3-5 word chunks, bold, bottom third, sized to ~6% of height."""
    fs = int(H * 0.06)
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,{fs},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,{max(2, fs // 12)},1,2,{W // 14},{W // 14},{int(H * 0.18)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines, chunk = [], []
    for k, w in enumerate(words):
        chunk.append(w)
        txt = "".join(x["w"] for x in chunk).strip()
        brk = len(chunk) >= 4 or len(txt) > 22 or re.search(r"[.,!?;:]$", w["w"].strip()) or k == len(words) - 1
        if brk:
            lines.append((chunk[0]["s"] - t0, chunk[-1]["e"] - t0 + 0.05, txt))
            chunk = []
    ev = [f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{t.replace('{', '(').replace('}', ')')}" for s, e, t in lines]
    open(path, "w").write(hdr + "\n".join(ev) + "\n")


def active_area(src, s, e):
    """Detect letterbox/pillarbox bars with ffmpeg cropdetect; returns 'w:h:x:y' or None."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-ss", f"{s:.2f}", "-i", src, "-t", f"{min(10, e - s):.2f}",
                        "-vf", "cropdetect=24:2:0", "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"crop=(\d+:\d+:\d+:\d+)", r.stderr)
    return collections.Counter(m).most_common(1)[0][0] if m else None


def face_center(src, s, e, area=None):
    """Median x-centre of the largest detected face across sampled frames (0..1)."""
    import cv2
    cap = cv2.VideoCapture(src)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    prof = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    xs = []
    for t in np.linspace(s, e, 8):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        if area:
            aw, ah, ax, ay = map(int, area.split(":"))
            fr = fr[ay:ay + ah, ax:ax + aw]
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        f = list(det.detectMultiScale(g, 1.1, 5, minSize=(40, 40)))
        f += list(prof.detectMultiScale(g, 1.1, 5, minSize=(40, 40)))
        f += [(g.shape[1] - x - w, y, w, h) for x, y, w, h in prof.detectMultiScale(cv2.flip(g, 1), 1.1, 5, minSize=(40, 40))]
        if f:
            x, y, w, h = max(f, key=lambda r: r[2] * r[3])
            xs.append((x + w / 2) / fr.shape[1])
    cap.release()
    return (float(np.median(xs)), len(xs)) if xs else (0.5, 0)


FORMATS = {"9x16": (720, 1280), "1x1": (1080, 1080), "16x9": (1280, 720), "4x5": (1080, 1350)}


def render(src, words, s, e, fmt, captions, out, cx, area=None):
    W, H = FORMATS[fmt]
    ar = W / H
    # crop the largest box of the target aspect ratio, centred on the face x
    crop = (f"crop='min(iw,ih*{ar:.5f})':'min(ih,iw/{ar:.5f})':"
            f"'max(0,min(iw-min(iw,ih*{ar:.5f}),{cx:.4f}*iw-min(iw,ih*{ar:.5f})/2))':'(ih-min(ih,iw/{ar:.5f}))/2'")
    vf = (f"crop={area}," if area else "") + f"{crop},scale={W}:{H}:flags=lanczos,setsar=1"
    if captions:
        ass = out.rsplit(".", 1)[0] + ".ass"
        write_ass(words, s, ass, W, H)
        vf += f",subtitles='{ass}'"
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", f"{s:.2f}", "-i", src, "-t", f"{e - s:.2f}",
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", "-y", out]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("words"); ap.add_argument("outdir")
    ap.add_argument("--wav", help="16 kHz mono wav (for energy); defaults to extracting one")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--formats", default="9x16")
    ap.add_argument("--captions", action="store_true")
    ap.add_argument("--heatmap")
    ap.add_argument("--offset", type=float, default=0.0, help="source timestamp of t=0 (for the report)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    W = json.load(open(a.words))["words"]
    sents = sentences(W)
    wav = a.wav or os.path.join(a.outdir, "_a.wav")
    if not a.wav:
        subprocess.run([FFMPEG, "-loglevel", "error", "-i", a.src, "-ac", "1", "-ar", "16000", "-y", wav], check=True)
    heat = json.load(open(a.heatmap)) if a.heatmap else None
    mode = "retention (most-replayed heatmap)" if heat else "content analysis (no retention data available)"
    chosen = pick(sents, wav, a.clips, heat)
    report = {"selection_mode": mode, "clips": [], "unavailable_formats": []}
    fmts = [f for f in a.formats.split(",") if f]
    for f in fmts:
        if f not in FORMATS:
            report["unavailable_formats"].append({"format": f, "reason": "unsupported aspect ratio"})
    for k, (sc, i, j, rs, top) in enumerate(chosen, 1):
        s = max(0.0, sents[i]["s"] - 0.15)
        e = sents[j]["e"] + 0.30
        if j + 1 < len(sents):
            e = min(e, (sents[j]["e"] + sents[j + 1]["s"]) / 2)  # stay inside the pause
        ws = [w for x in sents[i:j + 1] for w in x["words"]]
        area = active_area(a.src, s, e)
        cx, nface = face_center(a.src, s, e, area)
        files = []
        for f in fmts:
            if f in FORMATS:
                out = os.path.join(a.outdir, f"clip{k}_{f}.mp4")
                render(a.src, ws, s, e, f, a.captions, out, cx, area)
                files.append(os.path.basename(out))
        why = rs or ["self-contained passage with a clear opening and ending"]
        report["clips"].append({
            "clip": k, "start": round(s + a.offset, 2), "end": round(e + a.offset, 2), "duration": round(e - s, 2),
            "opening_line": sents[i]["text"], "closing_line": sents[j]["text"],
            "why": "; ".join(why) + f"; key topics: {', '.join(top)}",
            "score": round(sc, 2), "files": files,
            "crop": f"face-centred (x={cx:.2f}, {nface}/8 frames with a face)" if nface else "centre crop (no face found)",
            "active_area": area or "full frame",
            "cut_rule": "starts at a sentence start, ends at a sentence end inside the following pause",
        })
    json.dump(report, open(os.path.join(a.outdir, "report.json"), "w"), indent=1)
    md = [f"# Clip report\n\nSelection mode: **{mode}**\n"]
    for c in report["clips"]:
        hhmm = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
        md.append(f"## Clip {c['clip']}: {hhmm(c['start'])} to {hhmm(c['end'])} ({c['duration']:.0f} s)\n"
                  f"- Opens: \"{c['opening_line']}\"\n- Closes: \"{c['closing_line']}\"\n- Why: {c['why']}\n"
                  f"- Crop: {c['crop']}\n- Files: {', '.join(c['files'])}\n")
    for u in report["unavailable_formats"]:
        md.append(f"- Format {u['format']} not produced: {u['reason']}")
    open(os.path.join(a.outdir, "report.md"), "w").write("\n".join(md))
    print(json.dumps(report, indent=1)[:3000])


if __name__ == "__main__":
    main()

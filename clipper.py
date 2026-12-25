#!/usr/bin/env python3
"""Clip-Werkzeug: vods | prep VOD | cut config.json | build config.json
Arbeitet im aktuellen Ordner. Alle Zeiten in config.json sind Sekunden im VOD."""
import json, os, re, subprocess, sys, time, urllib.request
import numpy as np

CHANNEL = "funtastisch"
SR = 16000
BOTS = {"nightbot", "streamelements", "moobot", "streamlabs", "fossabot", "wizebot"}


def run(*a):
    subprocess.run(list(a), check=True)


def ytdlp_json(url, *a):
    r = subprocess.run(["yt-dlp", "--no-warnings", "-J", *a, url], capture_output=True, text=True)
    if r.returncode:
        sys.exit("yt-dlp: " + r.stderr[-600:])
    return json.loads(r.stdout)


def vods():
    d = ytdlp_json(f"https://www.twitch.tv/{CHANNEL}/videos?filter=archives&sort=time", "--flat-playlist", "--playlist-end", "6")
    for i, e in enumerate(d["entries"]):
        v = e["id"].lstrip("v")
        x = ytdlp_json(f"https://www.twitch.tv/videos/{v}") if i < 4 else {}
        print(v, f"{(e.get('duration') or 0) / 3600:.2f}h", x.get("live_status", "?"), x.get("upload_date", "?"), e.get("title"))


def fetch_chat(vod, dur):
    def get(o):
        q = [{"operationName": "VideoCommentsByOffsetOrCursor", "variables": {"videoID": vod, "contentOffsetSeconds": o},
              "extensions": {"persistedQuery": {"version": 1, "sha256Hash": "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"}}}]
        r = urllib.request.Request("https://gql.twitch.tv/gql", data=json.dumps(q).encode(),
                                   headers={"Client-ID": "kimne78kx3ncx6brgo4mv6wki5h1ko", "Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(r, timeout=20))[0]
        if d.get("errors"):
            raise RuntimeError(d["errors"])
        return ((d["data"]["video"] or {}).get("comments") or {}).get("edges", [])
    o, seen = 0, {}
    try:
        while o < dur:
            e = get(o)
            if not e:
                o += 30
                continue
            for x in e:
                x = x["node"]
                seen[x["id"]] = (x["contentOffsetSeconds"], (x["commenter"] or {}).get("displayName") or "",
                                 "".join(f["text"] for f in x["message"]["fragments"]))
            last = max(x["node"]["contentOffsetSeconds"] for x in e)
            o = last if last > o else o + 15
            time.sleep(.15)
    except Exception as ex:
        print("Chat nicht vollständig geladen:", ex, flush=True)
    return sorted(seen.values())


def audio():
    return np.memmap("a.wav", dtype=np.int16, mode="r", offset=44)


def prep(vod):
    url = f"https://www.twitch.tv/videos/{vod}"
    if not os.path.exists("a.wav"):
        run("yt-dlp", "-q", "--no-warnings", "-N", "8", "-f", "Audio_Only", "-o", "audio.mp4", url)
        run("ffmpeg", "-v", "error", "-y", "-i", "audio.mp4", "-ac", "1", "-ar", str(SR), "-map_metadata", "-1", "-fflags", "+bitexact", "a.wav")
    open("m3u.txt", "w").write(subprocess.check_output(["yt-dlp", "-q", "--no-warnings", "--get-url", "-f", "best", url], text=True).strip())
    a = audio()
    n = len(a) // SR
    print("Ton geladen,", n, "s", flush=True)
    c = fetch_chat(vod, n)
    json.dump(c, open("chat.json", "w"), ensure_ascii=False)
    print("Chat:", len(c), "Nachrichten", flush=True)
    db = np.array([20 * np.log10(np.sqrt(np.mean(a[i * SR:(i + 1) * SR].astype(np.float32) ** 2)) + 1) for i in range(n)])
    med = np.array([np.median(db[max(0, i - 150):i + 150]) for i in range(n)])
    lach = re.compile(r"(haha|ahah|x+d+|lol|lul|kekw|😂|🤣|💀|ome44|lach|ihh|eww|wtf|omg|oha|waas|digga|junge|neinn|crazy|krass|tuff|cook|aura|was hat er|was ist passiert|rip)", re.I)
    r, h, k = np.zeros(n + 200), np.zeros(n + 200), np.zeros(n + 200)
    F = []
    from collections import Counter
    oft = Counter(x.strip().lower() for _, _, x in c)
    for t, u, x in c:
        if u.lower() in BOTS or t >= n:
            continue
        if re.search(r"^!clip|clip (that|das|it)|clippt|clippen|\bclip\b", x, re.I) and "smpclips" not in x:
            k[t] += 1
        if x.startswith("!") or re.match(r"\W*\d+\W*(m|b|mio|k)?\b", x, re.I) or "http" in x or (oft[x.strip().lower()] > 40 and not lach.search(x)):
            continue
        F.append((t, x))
        r[t] += 1
        if lach.search(x):
            h[t] += 1
    s = []
    for t in range(20, n - 40):
        loud = min(np.sort(db[t - 10:t + 10] - med[t])[-4:].mean(), 14)
        s.append((r[t:t + 20].sum() * .3 + h[t:t + 20].sum() * 1.5 + min(k[t:t + 25].sum(), 4) * 2.5 + loud * .35, t))
    s.sort(reverse=True)
    p = []
    for x in s:
        if all(abs(x[1] - y[1]) > 60 for y in p):
            p.append(x)
        if len(p) == 32:
            break
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
    with open("kandidaten.txt", "w") as out:
        for i, (sc, t) in enumerate(p):
            b = max(0, t - 65)
            segs, _ = m.transcribe(a[b * SR:(t + 25) * SR].astype(np.float32) / 32768, language="de", beam_size=2,
                                   vad_filter=True, condition_on_previous_text=False)
            txt = " ".join(f"[{int(g.start + b)}]{g.text.strip()}" for g in segs)
            chat = " | ".join(x for tt, x in F if t - 2 <= tt <= t + 22)[:300]
            out.write(f"## {t} ({t // 3600}:{t % 3600 // 60:02}:{t % 60:02}) Punkte {sc:.1f}, Clip-Rufe {int(k[t:t + 25].sum())}\nCHAT: {chat}\nTON: {txt}\n\n")
            out.flush()
            print(i + 1, "/", len(p), flush=True)
    print("FERTIG prep -> kandidaten.txt", flush=True)


def cut(cfg):
    os.makedirs("src", exist_ok=True)
    u = open("m3u.txt").read().split()[0]
    a = audio()
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=2)
    W = json.load(open("words.json")) if os.path.exists("words.json") else {}
    P = ("Minecraft-Stream von Funtastisch auf HugoSMP. Digga, Baltop, Elytra, Railgun, Minecart, Spawner, Elo, Matcha, "
         "Lana Del Rey, Cola Zero, Custom Item, Base, Giveaway.")
    for c in cfg["clips"]:
        k, (s, e) = c["name"], c["range"]
        if not os.path.exists(f"src/{k}.mp4"):
            run("ffmpeg", "-v", "error", "-y", "-ss", str(s), "-i", u, "-t", str(e - s), "-c:v", "libx264", "-preset", "ultrafast",
                "-crf", "16", "-c:a", "aac", "-b:a", "192k", f"src/{k}.mp4")
        g, _ = m.transcribe(a[int(s * SR):int(e * SR)].astype(np.float32) / 32768, language="de", beam_size=5, word_timestamps=True,
                            initial_prompt=P, condition_on_previous_text=False)
        W[k] = [[round(w.start + s, 2), round(w.end + s, 2), w.word.strip()] for q in g for w in (q.words or [])]
        json.dump(W, open("words.json", "w"), ensure_ascii=False)
        run("ffmpeg", "-v", "error", "-y", "-i", f"src/{k}.mp4", "-vf", "fps=1/5,scale=480:-1,tile=4x5", "-frames:v", "1", f"src/{k}.jpg")
        line, last = "", -9
        for x, y, w in W[k]:
            if x - last > .8:
                line += f"\n[{x}]"
            line += " " + w
            last = y
        print("##", k, line, flush=True)
    print("FERTIG cut", flush=True)


def ts(x):
    return f"{int(x // 3600)}:{int(x % 3600 // 60):02}:{x % 60:05.2f}"


def ass(c, W):
    o, off = [], 0
    for s, e in c["segments"]:
        for a, b, w in W[c["name"]]:
            if a < s - .05 or a >= e - .1 or any(x <= a < y for x, y in c.get("drop", [])):
                continue
            w = c.get("fix", {}).get(w, w)
            if not w:
                continue
            if w[0] in "-," and len(w) > 1 and o:
                o[-1][2] += w
                o[-1][1] = min(b, e) - s + off
                continue
            o.append([max(a, s) - s + off, min(b, e) - s + off, w])
        off += e - s
    g, cur = [], []
    for w in o:
        if cur and (w[0] - cur[-1][1] > .6 or len(cur) >= 4 or sum(len(x[2]) + 1 for x in cur) + len(w[2]) > 20 or cur[-1][2][-1] in ".?!"):
            g.append(cur)
            cur = []
        cur.append(w)
    if cur:
        g.append(cur)
    st = "Inter,{},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{},{},5,70,70,0,1"
    h = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n[V4+ Styles]\n"
         "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
         f"Style: S,{st.format(84, 7, 2)}\nStyle: T,{st.format(50, 0, 0)}\n\n[Events]\n"
         "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
         f"Dialogue: 0,{ts(0)},{ts(off)},T,,0,0,0,,{{\\pos(540,658)}}{c['title']}\n")
    for i, q in enumerate(g):
        nxt = g[i + 1][0][0] if i + 1 < len(g) else off
        for j, w in enumerate(q):
            en = q[j + 1][0] if j + 1 < len(q) else min(w[1] + .35, nxt)
            t = " ".join("{\\c&H00E5FF&}" + x[2] + "{\\c&HFFFFFF&}" if m == j else x[2] for m, x in enumerate(q))
            h += f"Dialogue: 1,{ts(w[0])},{ts(max(en, w[0] + .05))},S,,0,0,0,,{{\\pos(540,1400)}}{t}\n"
    open(f"src/{c['name']}.ass", "w").write(h)
    return off


def build(cfg, only):
    os.makedirs("out", exist_ok=True)
    W = json.load(open("words.json"))
    cam, game = cfg.get("cam", "498:278:0:0"), cfg.get("game", "964:1080:502:0")
    for c in cfg["clips"]:
        k = c["name"]
        if only and k not in only:
            continue
        d, S, inp, f, m = ass(c, W), c["range"][0], [], "", len(c["segments"])
        cm, gm = c.get("cam", cam), c.get("game", game)
        crops = c.get("crops", {})
        for i, (s, e) in enumerate(c["segments"]):
            ci, gi = crops.get(str(i), [cm, gm])
            inp += ["-ss", str(round(s - S, 3)), "-t", str(round(e - s, 3)), "-i", f"src/{k}.mp4"]
            f += (f"[{i}:v]setpts=PTS-STARTPTS,split[x{i}][y{i}];[x{i}]crop={ci or cm},scale=1080:604:flags=bicubic,pad=1080:710:0:0:0x15101f,setsar=1[p{i}];"
                  f"[y{i}]crop={gi or gm},scale=1080:1210,setsar=1[g{i}];[p{i}][g{i}]vstack[v{i}];"
                  f"[{i}:a]asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={e - s - .05:.3f}:d=0.05[a{i}];")
        f += "".join(f"[v{i}][a{i}]" for i in range(m)) + (
            f"concat=n={m}:v=1:a=1[v][a];[v]ass=src/{k}.ass,format=yuv420p[o];[a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[b]")
        run("ffmpeg", "-v", "error", "-y", "-filter_threads", "2", *inp, "-filter_complex", f, "-map", "[o]", "-map", "[b]", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "23", "-maxrate", "5M", "-bufsize", "10M", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", f"out/{k}.mp4")
        run("ffmpeg", "-v", "error", "-y", "-i", f"out/{k}.mp4", "-vf", "fps=1/2,scale=200:-1,tile=10x4", "-frames:v", "1", f"out/{k}_check.jpg")
        print(k, f"{d:.1f}s", f"{os.path.getsize(f'out/{k}.mp4') / 1e6:.1f} MB", flush=True)
    print("FERTIG build", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:] or [""]
    if a[0] == "vods":
        vods()
    elif a[0] == "prep":
        prep(a[1])
    elif a[0] in ("cut", "build"):
        cfg = json.load(open(a[1]))
        cut(cfg) if a[0] == "cut" else build(cfg, a[2:])
    else:
        sys.exit(__doc__)

#!/usr/bin/env node
// patch-bot.mjs: Activity 8 voice (MMS-TTS English), shorter "not understood" reply, no "Hello <name>" spam.
// Run in the project folder:  node patch-bot.mjs      Safe to run twice. Needs patch-speak.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const BACKEND = String.raw`# [patch-tts] mms-voice: the same English voice as Activity 8 (Meta MMS-TTS, facebook/mms-tts-eng)
TTS_MODEL = os.environ.get("TTS_MODEL", "facebook/mms-tts-eng")
TTS_DIR = os.path.join(HERE, "..", "tts-model")          # shared by both apps, not committed
_tts = {"state": "loading", "error": "", "engine": None, "cache": {}}
_tts_lock = threading.Lock()


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"))


def int_to_en(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + int_to_en(n % 100) if n % 100 else "")
    for size, name in _SCALES:
        if n >= size:
            rest = n % size
            return int_to_en(n // size) + " " + name + (" " + int_to_en(rest) if rest else "")
    return str(n)


def compress_gaps(wav, sr, max_gap=0.18, thresh_db=-40.0, win=0.01):
    """Shorten silences longer than max_gap (seconds) INSIDE a waveform to max_gap.
    MMS/VITS sometimes samples a ~1s pause at a word boundary; this removes it.
    Leading and trailing silence are left untouched."""
    if len(wav) < sr // 10:
        return wav
    h = max(1, int(sr * win))
    n = len(wav) // h
    if n < 3:
        return wav
    env = np.sqrt((wav[: n * h].reshape(n, h) ** 2).mean(axis=1))
    peak = float(env.max())
    if peak <= 0:
        return wav
    quiet = env < peak * (10 ** (thresh_db / 20.0))
    voiced = np.flatnonzero(~quiet)
    if len(voiced) == 0:
        return wav
    first, last = int(voiced[0]), int(voiced[-1])
    keep = int(max_gap / win)
    out, i = [wav[: first * h]], first
    while i <= last:
        j = i
        while j <= last and quiet[j] == quiet[i]:
            j += 1
        seg = wav[i * h : j * h]
        if quiet[i] and (j - i) > keep:
            half = keep * h // 2
            seg = np.concatenate([seg[:half], seg[-half:]])
        out.append(seg)
        i = j
    out.append(wav[(last + 1) * h :])
    return np.concatenate(out).astype(np.float32)


def trim_edges(wav, sr, thresh_db=-40.0, win=0.01, pad=0.02, fade=0.008):
    """Cut leading/trailing near-silence (keeping 'pad' seconds) and add a tiny
    fade in/out so joined chunks don't click."""
    if len(wav) < sr // 20:
        return wav
    h = max(1, int(sr * win))
    n = len(wav) // h
    if n < 2:
        return wav
    env = np.sqrt((wav[: n * h].reshape(n, h) ** 2).mean(axis=1))
    peak = float(env.max())
    if peak <= 0:
        return wav
    voiced = np.flatnonzero(env >= peak * (10 ** (thresh_db / 20.0)))
    if len(voiced) == 0:
        return wav
    a = max(0, int(voiced[0]) * h - int(pad * sr))
    b = min(len(wav), (int(voiced[-1]) + 1) * h + int(pad * sr))
    out = wav[a:b].astype(np.float32).copy()
    f = min(int(fade * sr), len(out) // 2)
    if f > 1:
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def _tts_words(text):
    """MMS silently drops digits and punctuation, so numbers are spelled out first."""
    import re

    def number(m):
        whole, _, frac = m.group(0).partition(".")
        out = int_to_en(int(whole)) if len(whole) <= 12 else " ".join(_ONES[int(d)] for d in whole)
        if frac:
            out += " point " + " ".join(_ONES[int(d)] for d in frac)
        return " " + out + " "

    text = re.sub(r"\d+(\.\d+)?", number, text.replace("&", " and "))
    text = re.sub(r"[^a-zA-Z0-9\s'-]", " ", text).lower()
    return " ".join(text.split())


def _load_voice():
    try:
        import torch
        from transformers import AutoTokenizer, VitsModel
        print("[tts] loading the voice (first time downloads about 150 MB)...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR, local_files_only=True)
            model = VitsModel.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR, local_files_only=True)
        except OSError:
            tok = AutoTokenizer.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR)
            model = VitsModel.from_pretrained(TTS_MODEL, cache_dir=TTS_DIR)
        model.eval()
        model.noise_scale_duration = 0.1                   # same setting as Activity 8: no long random pauses
        torch.set_num_threads(2)                           # leave cores for the camera
        _tts.update(engine=(tok, model, torch), state="ready")
        print("[tts] voice ready", flush=True)
    except Exception as e:
        _tts.update(state="error", error="%s: %s" % (type(e).__name__, e))
        print("[tts] voice not available:", _tts["error"], flush=True)


def load_voice():
    threading.Thread(target=_load_voice, daemon=True).start()


def _synthesize(text):
    """Return the spoken text as base64 WAV."""
    import hashlib
    import io
    import wave
    tok, model, torch = _tts["engine"]
    with _tts_lock:
        if text in _tts["cache"]:
            return _tts["cache"][text]
        inputs = tok(text, return_tensors="pt")
        torch.manual_seed(int(hashlib.sha1(text.encode()).hexdigest(), 16) % (2 ** 31))
        with torch.inference_mode():
            audio = model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
        rate = int(model.config.sampling_rate)
        audio = trim_edges(compress_gaps(audio, rate), rate)
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if peak > 0:
            audio = audio / peak * 0.9
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        out = base64.b64encode(buf.getvalue()).decode()
        _tts["cache"][text] = out
        while len(_tts["cache"]) > 60:
            _tts["cache"].pop(next(iter(_tts["cache"])))
        return out


@eel.expose
def tts(text):
    if _tts["state"] != "ready":
        why = _tts["error"] if _tts["state"] == "error" else "the voice is still loading."
        return {"ok": False, "message": why}
    words = _tts_words(str(text)[:300])
    if not words:
        return {"ok": False, "message": "nothing to say."}
    try:
        import gevent                                      # run in a real thread so the video does not freeze
        return {"ok": True, "wav": gevent.get_hub().threadpool.apply(_synthesize, (words,))}
    except Exception as e:
        print("[tts] error:", repr(e))
        return {"ok": False, "message": repr(e)}


`;

const SCRIPT = String.raw`/* [patch-tts] mms-voice-script: play the Pi-generated MMS voice on this device */
let voiceCtx = null, voiceSource = null, voiceSeq = 0, voiceNoted = false;
function unlockVoice() {                                   // browsers only allow sound after a click or key press
  voiceCtx = voiceCtx || new (window.AudioContext || window.webkitAudioContext)();
  if (voiceCtx.state === 'suspended') voiceCtx.resume();
}
addEventListener('pointerdown', unlockVoice);
addEventListener('keydown', unlockVoice);
function stopVoice() {
  if (voiceSource) { try { voiceSource.stop(); } catch (e) {} voiceSource = null; }
  if (window.speechSynthesis) speechSynthesis.cancel();
  botQuietAt = 0;
}
function browserVoice(text) {                              // stand-in while the MMS voice is not ready
  if (!window.speechSynthesis) return;
  const u = botUtterance = new SpeechSynthesisUtterance(text);
  u.lang = 'en-US';
  botQuietAt = Date.now() + 1500 + text.length * 90;
  u.onend = () => { if (u === botUtterance) botQuietAt = Date.now() + 500; };
  speechSynthesis.speak(u);
}
botSay = async function (text) {
  botLog('bot', text);
  if (!voiceEnabled) return;
  const seq = ++voiceSeq;
  stopVoice();
  try {
    const r = await eel.tts(text)();
    if (seq !== voiceSeq) return;                          // something newer is being said
    if (!r.ok) {
      if (!voiceNoted) { voiceNoted = true; botLog('bot', 'Using the browser voice for now: ' + r.message); }
      browserVoice(text);
      return;
    }
    unlockVoice();
    const sound = await voiceCtx.decodeAudioData(Uint8Array.from(atob(r.wav), c => c.charCodeAt(0)).buffer);
    if (seq !== voiceSeq) return;
    const src = voiceSource = voiceCtx.createBufferSource();
    src.buffer = sound;
    src.connect(voiceCtx.destination);
    botQuietAt = Date.now() + sound.duration * 1000 + 500;   // the mic ignores our own voice
    src.start();
  } catch (e) { browserVoice(text); }
};

`;

let problems = 0;
function patch(file, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`  [WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n"), changed = false;
  for (const [title, done, find, make] of steps) {
    if (done(t)) { console.log(`  [skip] ${title}`); continue; }
    if (!find.test(t)) { console.log(`  [WARN] ${title}: expected code not found - not changed`); problems++; continue; }
    t = t.replace(find, make);
    changed = true;
    console.log(`  [ok]   ${title}`);
  }
  if (changed) fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
}
const has = (s) => (t) => t.includes(s);

for (const app of ["Object_Detection", "Facial_recog"]) {
  console.log(app);
  patch(path.join(root, app, "app.py"), [
    ["install torch + transformers on first run", has('("torch", "torch"'),
      /( +\("vosk", "vosk", False, None\),[^\n]*\n)/,
      (m) => m + '    ("torch", "torch", False, None),                # Activity 8 voice (MMS-TTS)\n    ("transformers", "transformers", False, None),\n'],
    ["use the small CPU build of torch", has("whl/cpu"),
      /"-m", "pip", "install", "--no-cache-dir", spec\]\)/,
      () => '"-m", "pip", "install", "--no-cache-dir", spec]\n                             + (["--index-url", "https://download.pytorch.org/whl/cpu"] if spec == "torch" else []))'],
    ["MMS English voice", has("[patch-tts] mms-voice"), /# \[patch-mic\] browser-mic:/, (m) => BACKEND + m],
    ["load the voice at startup", has("    load_voice()\n"), /^( +)fetch_model_if_missing\(\)\n(?= +print_urls)/m, (m, sp) => `${m}${sp}load_voice()\n`],
  ]);
  const steps = [
    ["page plays the MMS voice", has("[patch-tts] mms-voice-script"), /async function micStart\(\) \{/, (m) => SCRIPT + m],
    ["shorter 'not understood' reply", has("'I did not understand it.'"),
      /botSay\((["'])Sorry, I did not understand\.[^\n]*?\1\);/, () => "botSay('I did not understand it.');"],
  ];
  if (app === "Facial_recog") steps.push(["no more 'Hello <name>'", has("if (!e.known) botSay("),
    /botSay\(e\.known \? 'Hello ' \+ e\.name \+ '\.' : ('Unknown face detected[^\n]*?')\);/, (m, unknown) => `if (!e.known) botSay(${unknown});`]);
  patch(path.join(root, app, "web", "index.html"), steps);
}

const gi = path.join(root, ".gitignore");
const have = fs.existsSync(gi) ? fs.readFileSync(gi, "utf8") : "";
if (!have.split(/\r?\n/).includes("tts-model/")) {
  fs.writeFileSync(gi, have + (have && !have.endsWith("\n") ? "\n" : "") + "tts-model/\n");
  console.log(".gitignore\n  [ok]   tts-model/ ignored");
}
console.log(problems ? `\nFinished with ${problems} warning(s).` : "\nDone. Commit, push, pull on the Pi, then run python app.py with internet (first run installs the voice).");

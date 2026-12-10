#!/usr/bin/env node
// patch-piper.mjs: replaces the robotic MMS voice with Piper, a neural voice that sounds much more natural.
//  - runs 100% offline after the first download (about 60 MB), fast enough for a Raspberry Pi 4/5
//  - keeps punctuation, so the voice pauses and rises/falls like a person (MMS got lowercase text with no commas)
//  - if Piper cannot load, the old MMS voice is used as a fallback, and then the browser voice
//  - applies to BOTH apps (Object_Detection and Facial_recog); the voice file is shared in ../tts-model/piper
// Run in the repo root:  node patch-piper.mjs      Safe to run twice. Needs patch-tts (the MMS voice) applied first.
// Change voice:  PIPER_VOICE=en_US-ryan-high python app.py     Slower/faster:  PIPER_LENGTH=1.1 python app.py
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const PIPER = String.raw`# [patch-piper] natural voice: Piper neural text-to-speech (offline, runs well on a Raspberry Pi)
PIPER_VOICE = os.environ.get("PIPER_VOICE", "en_US-lessac-medium")   # try en_US-amy-medium, en_US-ryan-high, en_GB-alba-medium
PIPER_LENGTH = float(os.environ.get("PIPER_LENGTH", "1.0"))          # above 1.0 = slower, below 1.0 = faster
PIPER_DIR = os.path.join(TTS_DIR, "piper")
_piper = {"state": "loading", "error": "", "voice": None, "cache": {}}


def _piper_urls():
    lang, *mid, quality = PIPER_VOICE.split("-")             # en_US-lessac-medium -> en_US, lessac, medium
    base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/%s/%s/%s/%s/%s" % (
        lang.split("_")[0], lang, "-".join(mid), quality, PIPER_VOICE)
    return base + ".onnx", base + ".onnx.json"


def _piper_download(model_path):
    import shutil
    import urllib.request
    os.makedirs(PIPER_DIR, exist_ok=True)
    for url, dest in zip(_piper_urls(), (model_path, model_path + ".json")):
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            continue
        print("[tts] downloading", os.path.basename(dest), "(first time only)...", flush=True)
        with urllib.request.urlopen(url, timeout=90) as r, open(dest + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(dest + ".part", dest)                     # never leave a half-downloaded file behind


def _load_piper():
    try:
        from piper import PiperVoice
        model_path = os.path.join(PIPER_DIR, PIPER_VOICE + ".onnx")
        _piper_download(model_path)
        _piper["voice"] = PiperVoice.load(model_path)
        _piper["state"] = "ready"
        print("[tts] natural voice ready:", PIPER_VOICE, flush=True)
    except Exception as e:
        _piper.update(state="error", error="%s: %s" % (type(e).__name__, e))
        print("[tts] natural voice not available:", _piper["error"], flush=True)


def _piper_text(text):
    import re
    t = str(text).replace("&", " and ")
    t = re.sub(r"[*_` + "`" + String.raw`#<>|~^\\]", " ", t)          # markdown/symbols are not spoken
    return " ".join(t.split())[:400]


def _piper_synthesize(text):
    """Return the spoken text as a base64 WAV."""
    import io
    import wave
    with _tts_lock:
        if text in _piper["cache"]:
            return _piper["cache"][text]
        voice = _piper["voice"]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            if hasattr(voice, "synthesize_wav"):             # piper-tts 1.3+
                try:
                    from piper import SynthesisConfig
                    voice.synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=PIPER_LENGTH))
                except ImportError:
                    voice.synthesize_wav(text, w)
            else:                                            # older piper-tts
                voice.synthesize(text, w)
        out = base64.b64encode(buf.getvalue()).decode()
        _piper["cache"][text] = out
        while len(_piper["cache"]) > 60:
            _piper["cache"].pop(next(iter(_piper["cache"])))
        return out


def _piper_tts(text):
    spoken = _piper_text(text)
    if not spoken:
        return {"ok": False, "message": "nothing to say."}
    try:
        import gevent                                        # real thread, so the video does not freeze
        return {"ok": True, "wav": gevent.get_hub().threadpool.apply(_piper_synthesize, (spoken,))}
    except Exception as e:
        print("[tts] error:", repr(e))
        return {"ok": False, "message": repr(e)}


def _load_best_voice():
    _load_piper()
    if _piper["voice"] is None:                              # fall back to the old MMS voice
        _load_voice()


def load_voice():
    threading.Thread(target=_load_best_voice, daemon=True).start()
`;

let problems = 0;
function patch(file, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-piper]")) { console.log(`[skip] ${name} (already patched)`); return; }
  const missing = steps.filter(([find]) => !find.test(t));
  if (missing.length) {
    console.log(`[WARN] ${name}: expected code not found - not changed`);
    missing.forEach(([find]) => console.log("         missing: " + find));
    problems++;
    return;
  }
  for (const [find, make] of steps) t = t.replace(find, make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}

for (const app of ["Object_Detection", "Facial_recog"]) {
  patch(path.join(root, app, "app.py"), [
    // piper-tts is installed automatically on the next run (optional: the old voice stays as fallback)
    [/ +\("torch", "torch", False, None\),[^\n]*\n/,
      (m) => '    ("piper", "piper-tts", False, None),            # natural voice (Piper)\n' + m],
    // the old load_voice() becomes: try Piper first, MMS second
    [/def load_voice\(\):\n    threading\.Thread\(target=_load_voice, daemon=True\)\.start\(\)\n/, () => PIPER],
    // tts(): use Piper whenever it is ready
    [/@eel\.expose\ndef tts\(text\):\n/, (m) => m + `    if _piper["voice"] is not None:                          # [patch-piper]
        return _piper_tts(text)
    if _piper["state"] == "loading":
        return {"ok": False, "message": "the natural voice is still loading."}
`],
  ]);
}

console.log(problems
  ? `\nFinished with ${problems} warning(s).`
  : "\nDone. Commit, push, pull on the Pi, then run python app.py with internet (installs piper-tts and downloads the voice once).");

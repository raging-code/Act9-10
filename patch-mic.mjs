#!/usr/bin/env node
// patch-mic.mjs: use the microphone of the PC/phone that has the web app open (both apps).
// Run in the project folder:  node patch-mic.mjs      Safe to run twice. Backups: *.pre-mic.bak
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const BACKEND = (grammar) => String.raw`# [patch-mic] browser-mic: the audio comes from the browser, speech is recognised here (offline)
VOSK_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
_vosk = {"model": None, "status": "", "recs": {}, "next": 0}


def _model_dir():
    for p in (VOSK_MODEL_PATH, os.path.join("..", VOSK_MODEL_PATH)):     # app folder or project folder
        if os.path.isfile(os.path.join(p, "am", "final.mdl")):
            return p
    return None


def _download_model():
    import shutil
    import urllib.request
    import zipfile
    tmp = "models/.vosk-download"
    try:
        _vosk["status"] = "downloading"
        print("[voice] downloading the speech model (about 40 MB, first time only)...", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        zpath = os.path.join(tmp, "model.zip")
        with urllib.request.urlopen(VOSK_URL, timeout=60) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        shutil.rmtree(VOSK_MODEL_PATH, ignore_errors=True)               # leftover of a broken copy
        os.replace(os.path.join(tmp, os.path.basename(VOSK_MODEL_PATH)), VOSK_MODEL_PATH)
        _vosk["status"] = ""
        print("[voice] speech model ready")
    except Exception as e:
        _vosk["status"] = "download failed: %s" % e
        print("[voice]", _vosk["status"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fetch_model_if_missing():
    if VoskModel is not None and not _model_dir() and _vosk["status"] != "downloading":
        _vosk["status"] = "downloading"
        threading.Thread(target=_download_model, daemon=True).start()


@eel.expose
def mic_start():
    if VoskModel is None:
        return {"ok": False, "message": "vosk is not installed. Delete .venv/optional_failed.txt and restart, or: .venv/bin/pip install vosk"}
    if _vosk["model"] is None:
        d = _model_dir()
        if not d:
            failed = _vosk["status"].startswith("download failed")
            msg = _vosk["status"] if failed else "The speech model is still downloading. Try again in a minute."
            fetch_model_if_missing()
            return {"ok": False, "message": msg}
        _vosk["model"] = VoskModel(d)
    _vosk["next"] += 1
    recs = _vosk["recs"]
    recs[_vosk["next"]] = KaldiRecognizer(_vosk["model"], 16000, __GRAMMAR__)
    while len(recs) > 8:                                  # tabs closed without pressing Stop
        recs.pop(next(iter(recs)))
    return {"ok": True, "id": _vosk["next"]}


@eel.expose
def mic_audio(mic_id, b64):
    """16 kHz mono 16-bit audio from one browser; the text goes back to that browser only."""
    rec = _vosk["recs"].get(mic_id)
    if rec is None:
        return {"ok": False}
    speaking = time.time() < state["speaking_until"] or (_speak_proc is not None and _speak_proc.poll() is None)
    if speaking:                                          # do not listen to our own voice
        return {"ok": True, "text": ""}
    text = ""
    if rec.AcceptWaveform(base64.b64decode(b64)):
        text = json.loads(rec.Result()).get("text", "").replace("[unk]", "").strip()
    return {"ok": True, "text": text}


@eel.expose
def mic_stop(mic_id):
    _vosk["recs"].pop(mic_id, None)


# [patch-mic] https: browsers only allow the microphone on https:// (or localhost)
def enable_https():
    """Serve over HTTPS with a self-signed certificate. Set HTTP=1 to keep plain http."""
    if os.environ.get("HTTP") == "1":
        return "http"
    cert, key = "certs/cert.pem", "certs/key.pem"
    try:
        if not (os.path.isfile(cert) and os.path.isfile(key)):
            os.makedirs("certs", exist_ok=True)
            with open("certs/.gitignore", "w") as f:
                f.write("*\n")                            # never commit the private key
            names = ",".join(["DNS:localhost", "IP:127.0.0.1"] + ["IP:" + i for i in lan_ips()])
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                            "-subj", "/CN=pi-vision", "-addext", "subjectAltName=" + names,
                            "-keyout", key, "-out", cert], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        import functools
        import ssl
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)   # fail here, not later
        from gevent import pywsgi
        pywsgi.WSGIServer = functools.partial(pywsgi.WSGIServer, certfile=cert, keyfile=key)
        return "https"
    except Exception as e:
        print("[https] not available (%r). Microphone will only work on http://localhost" % e)
        return "http"


`.replace("__GRAMMAR__", grammar);

const SCRIPT = String.raw`/* [patch-mic] browser-mic-script: use the mic of the device showing this page */
let mic = null, micBusy = false;
handleVoice = function () {};                              // the Pi's own microphone is no longer used

function micLabel(on) { listening = on; setMic(); }

function micStop() {
  const m = mic;
  mic = null;
  micLabel(false);
  if (!m) return;
  m.node.disconnect();
  m.src.disconnect();
  m.stream.getTracks().forEach(t => t.stop());
  m.ctx.close();
  eel.mic_stop(m.id);
}

async function micStart() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    botLog('bot', 'The browser blocks the microphone on this address. Open the https:// link printed by python app.py.');
    return;
  }
  let stream, ctx;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    const r = await eel.mic_start()();
    if (!r.ok) throw new Error(r.message);
    const src = ctx.createMediaStreamSource(stream), node = ctx.createScriptProcessor(4096, 1, 1);
    const m = { stream, ctx, src, node, id: r.id };
    const step = ctx.sampleRate / 16000;                   // browsers record at 44.1/48 kHz, Vosk wants 16 kHz
    let out = [], pos = 0, sum = 0, n = 0;
    node.onaudioprocess = e => {
      for (const v of e.inputBuffer.getChannelData(0)) {
        sum += v; n++; pos++;
        if (pos >= step) { pos -= step; out.push(Math.max(-1, Math.min(1, sum / n)) * 32767); sum = 0; n = 0; }
      }
      if (out.length < 4000 || mic !== m) return;          // send about 4 times a second
      const bytes = new Uint8Array(new Int16Array(out).buffer);
      out = [];
      eel.mic_audio(m.id, btoa(String.fromCharCode.apply(null, bytes)))().then(a => {
        if (mic !== m) return;
        if (!a.ok) { micStop(); botLog('bot', 'The microphone session ended. Press Start listening again.'); }
        else if (a.text) runCommand(a.text);
      });
    };
    src.connect(node);
    node.connect(ctx.destination);                         // required for onaudioprocess to run
    mic = m;
    micLabel(true);
    botLog('bot', 'Listening with this device’s microphone…');
  } catch (e) {
    if (stream) stream.getTracks().forEach(t => t.stop());
    if (ctx) ctx.close();
    botLog('bot', e.name === 'NotAllowedError' ? 'Microphone permission was denied. Allow it in the address bar, then try again.'
      : e.name === 'NotFoundError' ? 'No microphone found on this device.' : e.message);
  }
}

{
  const old = $('mic-btn'), btn = old.cloneNode(true);     // drops the old "Pi microphone" click handler
  old.replaceWith(btn);
  btn.addEventListener('click', async () => {
    if (micBusy) return;
    micBusy = true;
    voiceEnabled = true;
    if (mic) micStop(); else await micStart();
    micBusy = false;
  });
}

`;

let problems = 0;
function patch(file, steps) {
  if (!fs.existsSync(file)) { console.log(`  [WARN] ${path.relative(root, file)} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let text = raw.replace(/\r\n/g, "\n"), changed = false;
  for (const [title, marker, find, make] of steps) {
    if (text.includes(marker)) { console.log(`  [skip] ${title} (already patched)`); continue; }
    if (!find.test(text)) { console.log(`  [WARN] ${title}: expected code not found - not changed`); problems++; continue; }
    text = text.replace(find, make);
    changed = true;
    console.log(`  [ok]   ${title}`);
  }
  if (!changed) return;
  if (!fs.existsSync(file + ".pre-mic.bak")) fs.writeFileSync(file + ".pre-mic.bak", raw);
  fs.writeFileSync(file, crlf ? text.replace(/\n/g, "\r\n") : text);
}

for (const [app, grammar] of [["Object_Detection", "_grammar()"], ["Facial_recog", "GRAMMAR"]]) {
  console.log(app);
  patch(path.join(root, app, "app.py"), [
    ["server: receive browser audio, download the speech model, HTTPS", "# [patch-mic] browser-mic:",
      /# -+ MAIN\n/, (m) => BACKEND(grammar) + m],
    ["start HTTPS and fetch the model at startup", "# [patch-mic] start",
      /^( +)print_urls\(\)\n/m, (m, sp) => `${sp}SCHEME = enable_https()   # [patch-mic] start\n${sp}fetch_model_if_missing()\n${sp}print_urls(SCHEME)\n`],
    ["printed links use https", 'def print_urls(scheme="http")',
      /def print_urls\(\):[\s\S]*?flush=True\)\n/, (m) => m.replace("def print_urls():", 'def print_urls(scheme="http"):').replaceAll("http://", "{scheme}://")],
  ]);
  patch(path.join(root, app, "web", "index.html"), [
    ["page: Start listening uses this device's microphone", "[patch-mic] browser-mic-script",
      /loadCameras\(\);\nloop\(\);\n<\/script>/, (m) => SCRIPT + m],
  ]);
}
console.log(problems ? `\nFinished with ${problems} warning(s).` : "\nDone. Restart python app.py, then open the https:// link it prints.");

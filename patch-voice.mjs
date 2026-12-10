#!/usr/bin/env node
// patch-voice.mjs: show what the mic hears, finish phrases reliably, never stay deaf, no vocabulary warnings.
// Run in the project folder:  node patch-voice.mjs      Safe to run twice. Needs patch-mic.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const AUDIO = String.raw`def mic_audio(mic_id, b64):
    """16 kHz mono 16-bit audio from one browser. Returns level, live words and finished command."""
    rec = _vosk["recs"].get(mic_id)
    if rec is None:
        return {"ok": False}
    data = base64.b64decode(b64)
    level = float(np.abs(np.frombuffer(data, np.int16).astype(np.int32)).max()) / 32767 if data else 0.0
    if time.time() < state["speaking_until"]:             # [patch-voice] time limit only: a stuck espeak cannot deafen us
        return {"ok": True, "level": level, "partial": "", "text": "", "paused": True}
    text, partial = "", ""
    last = _vosk.setdefault("last", {})
    clean = lambda s: " ".join(w for w in s.split() if w != "[unk]")
    if rec.AcceptWaveform(data):
        text = clean(json.loads(rec.Result()).get("text", ""))
        last.pop(mic_id, None)
    else:
        partial = clean(json.loads(rec.PartialResult()).get("partial", ""))
        words, count = last.get(mic_id, ("", 0))
        count = count + 1 if partial and partial == words else 0
        last[mic_id] = (partial, count)
        if count >= 5:                                    # same words for about 1.3 s: room noise hid the pause
            text = clean(json.loads(rec.FinalResult()).get("text", ""))
            partial = ""
            last.pop(mic_id, None)
    if text:
        print("[voice] heard:", text, flush=True)
    return {"ok": True, "level": level, "partial": partial, "text": text}


`;

const GRAMMAR = (g) => String.raw`words = json.loads(${g})                            # [patch-voice] only words the model knows
    known = getattr(_vosk["model"], "vosk_model_find_word", None)
    if known:
        words = [w for w in words if w == "[unk]" or known(w) >= 0]
    recs[_vosk["next"]] = KaldiRecognizer(_vosk["model"], 16000, json.dumps(words))
`;

const SHOW = String.raw`/* [patch-voice] mic-status: level bar + live words */
function micStatus(text) {
  let el = $('mic-status');
  if (!el) {
    el = document.createElement('div');
    el.id = 'mic-status';
    el.className = 'hint';
    el.setAttribute('aria-live', 'off');
    el.style.cssText = 'margin-top:8px;min-height:34px';
    $('mic-btn').after(el);
  }
  el.textContent = text;
}
function micShow(a) {
  if (!mic) return;
  const now = Date.now();
  if (a.level > 0.03) mic.soundAt = now;
  const bars = Math.min(10, Math.round(Math.sqrt(a.level || 0) * 10));
  const note = a.paused ? 'paused while Mini-Bot is talking'
    : a.partial ? 'hearing: ' + a.partial
    : now - mic.soundAt > 5000 ? 'no sound from this microphone: check it is not muted and is the right one'
    : 'say a command, e.g. "what do you see"';
  micStatus('Mic [' + '|'.repeat(bars) + '·'.repeat(10 - bars) + '] ' + mic.device + ' · ' + note);
}

`;

let problems = 0;
function patch(file, marker, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`  [WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes(marker)) { console.log(`  [skip] ${name} (already patched)`); return; }
  for (const [find, make] of steps) {                       // all or nothing
    if (!find.test(t)) { console.log(`  [WARN] ${name}: expected code not found - not changed`); problems++; return; }
    t = t.replace(find, make);
  }
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`  [ok]   ${name}`);
}

for (const [app, grammar] of [["Object_Detection", "_grammar()"], ["Facial_recog", "GRAMMAR"]]) {
  console.log(app);
  patch(path.join(root, app, "app.py"), "[patch-voice]", [
    [/def mic_audio\(mic_id, b64\):[\s\S]*?(?=@eel\.expose\ndef mic_stop)/, () => AUDIO],
    [/recs\[_vosk\["next"\]\] = KaldiRecognizer\(_vosk\["model"\], 16000, [^\n]*\)\n/, () => GRAMMAR(grammar)],
  ]);
  patch(path.join(root, app, "web", "index.html"), "[patch-voice]", [
    [/async function micStart\(\) \{/, (m) => SHOW + m],
    [/else if \(a\.text\) runCommand\(a\.text\);/, () => "else { micShow(a); if (a.text) runCommand(a.text); }"],
    [/const m = \{ stream, ctx, src, node, id: r\.id \};/, () => "const m = { stream, ctx, src, node, id: r.id, soundAt: Date.now(), device: stream.getAudioTracks()[0].label || 'microphone' };"],
    [/  micLabel\(false\);\n  if \(!m\) return;\n/, () => "  micLabel(false);\n  if (!m) return;\n  micStatus('Microphone off.');\n"],
  ]);
}
console.log(problems ? `\nFinished with ${problems} warning(s).` : "\nDone. Commit, push, pull on the Pi, restart python app.py and refresh the page.");

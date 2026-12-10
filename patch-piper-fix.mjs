#!/usr/bin/env node
// patch-piper-fix.mjs: makes the natural Piper voice actually get used.
// What went wrong: the Pi disk was full ("No space left on device"), so Piper's voice file could not be downloaded.
// The app then quietly fell back to the old robotic MMS voice (which was already on disk), so nothing looked broken.
// This patch:
//  1. checks free disk space BEFORE downloading and deletes half-downloaded leftovers (they eat space too)
//  2. no longer hides the failure behind the robotic voice: if Piper fails you see the reason in the app and the log
//     (the old MMS voice only runs if you start with  TTS_FALLBACK=mms python app.py )
//  3. stops auto-installing torch + transformers (over 1 GB per app, only the old robotic voice needed them)
//  4. uses the new package name piper_tts (the old name "piper" prints a deprecation warning and stops working in piper 2.0)
// Run in the repo root:  node patch-piper-fix.mjs      Safe to run twice. Needs patch-piper.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const IMPORT_HELPER = String.raw`def _piper_import(name):                                    # [patch-piper-fix] new package name first, old one as fallback
    for mod in ("piper_tts", "piper"):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ImportError("piper-tts is not installed (pip install piper-tts)")


`;

const DISK_CHECK = String.raw`    os.makedirs(PIPER_DIR, exist_ok=True)
    for leftover in os.listdir(PIPER_DIR):                   # [patch-piper-fix] half-downloaded files waste space
        if leftover.endswith(".part"):
            os.remove(os.path.join(PIPER_DIR, leftover))
    if not (os.path.isfile(model_path) and os.path.isfile(model_path + ".json")):
        free = shutil.disk_usage(PIPER_DIR).free
        if free < 150 * 1024 * 1024:
            raise OSError("not enough free disk space for the voice (%d MB free, 150 MB needed). "
                          "Free some space on the Pi, then restart." % (free // (1024 * 1024)))
`;

let problems = 0;
function patch(file, steps) {
  const name = path.relative(root, file);
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; return; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-piper-fix]")) { console.log(`[skip] ${name} (already patched)`); return; }
  const missing = steps.filter(([find, , optional]) => !optional && !find.test(t));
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
    // 4. new package name; also accept the old import name when checking what is installed
    [/\("piper", "piper-tts", False, None\)/, () => '("piper_tts|piper", "piper-tts", False, None)'],
    [/from piper import PiperVoice\n/, () => "PiperVoice = _piper_import(\"PiperVoice\")\n"],
    [/from piper import SynthesisConfig\n/, () => "SynthesisConfig = _piper_import(\"SynthesisConfig\")\n"],
    [/def _piper_urls\(\):/, (m) => IMPORT_HELPER + m],
    // 1. disk space + leftovers
    [/    os\.makedirs\(PIPER_DIR, exist_ok=True\)\n/, () => DISK_CHECK],
    // 2. no silent fallback to the robotic voice
    [/    if _piper\["voice"\] is None:                              # fall back to the old MMS voice\n        _load_voice\(\)\n/,
      () => `    if _piper["voice"] is None and os.environ.get("TTS_FALLBACK") == "mms":   # [patch-piper-fix] old voice only on request
        _load_voice()
`],
    [/    if _piper\["state"\] == "loading":\n        return \{"ok": False, "message": "the natural voice is still loading\."\}\n/,
      (m) => m + `    if _piper["state"] == "error" and _tts["state"] != "ready":
        return {"ok": False, "message": "natural voice not available (" + _piper["error"] + ")"}
`],
    // 3. torch + transformers were only for the old voice
    [/ +\("torch", "torch", False, None\),[^\n]*\n/, () => "", true],
    [/ +\("transformers", "transformers", False, None\),[^\n]*\n/, () => "", true],
  ]);
}

console.log(problems
  ? `\nFinished with ${problems} warning(s).`
  : `\nDone. Now free disk space on the Pi (see the commands in the chat), push, pull, then run python app.py.
Look for "[tts] natural voice ready" in the log.`);

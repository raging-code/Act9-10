#!/usr/bin/env node
// patch-alarm-stop.mjs: the buzzer must stop when the foreign / unknown object is gone (Object_Detection).
// What it changes:
//  1. Time-based hold: the buzzer only sounds while a foreign object was SEEN within the last ALARM_HOLD seconds
//     (default 1.0). If detection stalls or the object disappears, the buzzer stops by itself.
//  2. The buzzer loop switches the pin off on every idle tick, so a stuck pin (for example after Ctrl+C / "Aborted") is released.
//  3. The terminal prints why the alarm turned on and when it turned off:
//        [alarm] ON  <- unknown object 1.00      [alarm] OFF
//     If it never prints OFF while the view is empty, the label in the ON line is what keeps triggering it.
// Run in the repo root:  node patch-alarm-stop.mjs      Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const file = path.join(root, "Object_Detection", "app.py");
if (!fs.existsSync(file)) { console.log("[WARN] Object_Detection/app.py not found (run this in the repo root)"); process.exit(1); }

const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
let t = raw.replace(/\r\n/g, "\n");
if (t.includes("[patch-alarm-stop]")) { console.log("[skip] Object_Detection/app.py (already patched)"); process.exit(0); }

const A = /^FOREIGN_FRAMES\s*=\s*\d+.*$/m;
const B = /^( *)state\["alarm"\] = state\["foreign_streak"\] >= FOREIGN_FRAMES\s*$/m;
const C = /^( *)alarm = state\["alarm"\] and not state\["muted"\] and now > state\["silence_until"\]\s*$/m;
const D = /^( *)else:\n( *)time\.sleep\(0\.1\)\n/m;
const E = /^( *)has_foreign = any\(.*\)\s*(#.*)?$/m;
const missing = [["FOREIGN_FRAMES line", A], ["state alarm line", B], ["buzzer alarm line", C], ["buzzer idle branch", D], ["has_foreign line", E]].filter(([, r]) => !r.test(t));
if (missing.length) { missing.forEach(([n]) => console.log("[WARN] not found: " + n)); console.log("Nothing changed."); process.exit(1); }

t = t.replace(A, m => m + `\nALARM_HOLD      = float(os.environ.get("ALARM_HOLD", "1.0"))   # buzzer stops this many seconds after the last foreign detection  [patch-alarm-stop]\n_alarm_log = {"on": False, "seen": 0.0}                                   # [patch-alarm-stop]`);

// remember when a foreign object was last seen + log the cause
t = t.replace(E, (m, ind) => `${m}
${ind}_why = [d for d in cached if d["foreign"] and (d["conf"] >= ALARM_MIN_CONF if d["cls"] != -1 else ALARM_UNKNOWN)]  # [patch-alarm-stop]
${ind}if has_foreign:
${ind}    _alarm_log["seen"] = time.time()
${ind}    state["foreign_seen"] = _alarm_log["seen"]`);

t = t.replace(B, (m, ind) => `${m}
${ind}if state["alarm"] and not _alarm_log["on"]:  # [patch-alarm-stop]
${ind}    print("[alarm] ON  <- " + ", ".join("%s %.2f" % (d["label"], d["conf"]) for d in _why[:4]))
${ind}if not state["alarm"] and _alarm_log["on"]:
${ind}    print("[alarm] OFF")
${ind}_alarm_log["on"] = state["alarm"]`);

// buzzer loop: time-based hold
t = t.replace(C, (m, ind) => `${ind}alarm = (state["alarm"] and not state["muted"] and now > state["silence_until"]\n${ind}         and now - state.get("foreign_seen", 0.0) < ALARM_HOLD)  # [patch-alarm-stop]`);

// idle: always release the pin
t = t.replace(D, (m, i1, i2) => `${i1}else:\n${i2}if bz:                                    # [patch-alarm-stop] make sure the pin is released\n${i2}    try:\n${i2}        bz.stop()\n${i2}    except Exception:\n${i2}        pass\n${i2}time.sleep(0.1)\n`);

fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
console.log("[ok]   Object_Detection/app.py");
console.log("\nDone. git add -A && git commit -m \"Alarm stops when object is gone\" && git push, then git pull on the Pi.");
console.log("Watch the terminal: [alarm] ON <- label ... and [alarm] OFF");
console.log("Longer hold:  ALARM_HOLD=2 python app.py");

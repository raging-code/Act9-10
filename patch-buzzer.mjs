#!/usr/bin/env node
// patch-buzzer.mjs: stops the buzzer from being on all the time (Object_Detection).
// Why it was always on: every detection that is not in "Expected objects" (default: only "person") counts as foreign.
// With the lower confidence + YOLO, weak guesses (chair, tv, bottle at 30%) stay in view and keep the alarm latched.
// This patch:
//  1. the ALARM only counts foreign detections with confidence >= ALARM_MIN_CONF (default 0.55).
//     Weak ones still get a red box, they just no longer sound the buzzer.
//  2. the object must stay in view for 10 frames (was 5)
//  3. "unknown object" blobs (background difference) can be switched off for the alarm:  ALARM_UNKNOWN=off python app.py
// Run in the repo root:  node patch-buzzer.mjs      Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const file = path.join(root, "Object_Detection", "app.py");
if (!fs.existsSync(file)) { console.log("[WARN] Object_Detection/app.py not found (run this in the repo root)"); process.exit(1); }

const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
let t = raw.replace(/\r\n/g, "\n");
if (t.includes("[patch-buzzer]")) { console.log("[skip] Object_Detection/app.py (already patched)"); process.exit(0); }

const A = /^FOREIGN_FRAMES\s*=\s*\d+.*$/m;
const B = /^( *)has_foreign = any\(d\["foreign"\] for d in cached\)\s*$/m;
const missing = [["FOREIGN_FRAMES line", A], ["has_foreign line", B]].filter(([, r]) => !r.test(t));
if (missing.length) { missing.forEach(([n]) => console.log("[WARN] not found: " + n)); console.log("Nothing changed."); process.exit(1); }

t = t.replace(A, `FOREIGN_FRAMES   = 10          # consecutive frames before the alarm starts  [patch-buzzer]
ALARM_MIN_CONF   = float(os.environ.get("ALARM_MIN_CONF", "0.55"))   # weaker foreign detections get a box but no buzzer  [patch-buzzer]
ALARM_UNKNOWN    = os.environ.get("ALARM_UNKNOWN", "on").lower() != "off"  # off = "unknown object" blobs never sound the buzzer  [patch-buzzer]`);
t = t.replace(B, (m, ind) => `${ind}has_foreign = any(d["foreign"] and (d["conf"] >= ALARM_MIN_CONF if d["cls"] != -1 else ALARM_UNKNOWN) for d in cached)  # [patch-buzzer]`);

fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
console.log("[ok]   Object_Detection/app.py");
console.log("\nDone. git add -A && git commit -m \"Buzzer fix\" && git push, then git pull on the Pi.");
console.log("Still too sensitive:  ALARM_MIN_CONF=0.7 python app.py");
console.log("Only red 'unknown object' boxes trigger it:  ALARM_UNKNOWN=off python app.py");

#!/usr/bin/env node
// patch-wincam.mjs: webcam on Windows. On Windows the app opened the camera with cv2.CAP_ANY, which in new OpenCV
// builds picks FFmpeg. FFmpeg cannot open your webcam ("No USB webcam found" plus a flood of
// "Camera index out of range" warnings). This uses DirectShow on Windows instead (Linux/Pi is not changed).
// If DirectShow does not work on your PC:  set CAM_BACKEND=CAP_MSMF   (PowerShell: $env:CAM_BACKEND="CAP_MSMF")
// Run in the repo root:  node patch-wincam.mjs      Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
let bad = 0;
for (const app of ["Object_Detection", "Facial_recog"]) {
  const file = path.join(root, app, "app.py");
  if (!fs.existsSync(file)) { console.log(`[skip] ${app}/app.py not found`); continue; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  const t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-wincam]")) { console.log(`[skip] ${app}/app.py (already patched)`); continue; }
  const re = /cv2\.CAP_V4L2 if os\.name != "nt" else cv2\.CAP_ANY/g;
  const n = (t.match(re) || []).length;
  if (!n) { console.log(`[WARN] ${app}/app.py: camera open code not found, not changed`); bad++; continue; }
  const out = t.replace(re, 'cv2.CAP_V4L2 if os.name != "nt" else getattr(cv2, os.environ.get("CAM_BACKEND", "CAP_DSHOW"), cv2.CAP_ANY)')
               .replace(/^(import importlib\.util\n)/m, "$1# [patch-wincam] Windows webcam uses DirectShow (CAM_BACKEND=CAP_MSMF to change)\n");
  fs.writeFileSync(file, crlf ? out.replace(/\n/g, "\r\n") : out);
  console.log(`[ok]   ${app}/app.py (${n} place${n > 1 ? "s" : ""})`);
}
console.log(bad ? "\nFinished with warnings." : "\nDone. Restart python app.py. Linux/Pi behaviour is unchanged.");

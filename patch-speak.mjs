#!/usr/bin/env node
// patch-speak.mjs: Mini-Bot talks on the device that has the web app open (not on the Pi).
// Run in the project folder:  node patch-speak.mjs      Safe to run twice. Needs patch-mic.mjs applied first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const SPEAK = String.raw`/* [patch-speak] browser-speech: speak on this device */
let botQuietAt = 0, speechWarned = false, botUtterance = null;
const botTalking = () => Date.now() < botQuietAt;
function speechProblem(why) {
  botQuietAt = 0;
  if (!speechWarned) { speechWarned = true; botLog('bot', 'This browser could not speak (' + why + '). Check the volume, or try Edge or Chrome.'); }
}
botSay = function (text) {
  botLog('bot', text);
  if (!voiceEnabled) return;
  if (!window.speechSynthesis) { speechProblem('not supported'); return; }
  speechSynthesis.cancel();
  const u = botUtterance = new SpeechSynthesisUtterance(text);   // kept in a variable so onend still fires
  u.lang = 'en-US';
  botQuietAt = Date.now() + 1500 + text.length * 90;             // upper limit in case the browser never says it ended
  u.onend = () => { if (u === botUtterance) botQuietAt = Date.now() + 500; };
  u.onerror = e => { if (u === botUtterance && e.error !== 'interrupted' && e.error !== 'canceled') speechProblem(e.error); };
  speechSynthesis.speak(u);
};

`;

let problems = 0;
for (const app of ["Object_Detection", "Facial_recog"]) {
  const file = path.join(root, app, "web", "index.html");
  const name = `${app}/web/index.html`;
  if (!fs.existsSync(file)) { console.log(`[WARN] ${name} not found`); problems++; continue; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-speak]")) { console.log(`[skip] ${name} (already patched)`); continue; }
  const steps = [
    [/async function micStart\(\) \{/, (m) => SPEAK + m],
    // while the bot talks, send silence so it does not hear itself
    [/const bytes = new Uint8Array\(new Int16Array\(out\)\.buffer\);/,
      () => "const pcm = new Int16Array(out), talking = botTalking();\n      if (talking) pcm.fill(0);\n      const bytes = new Uint8Array(pcm.buffer);"],
    [/else \{ (micShow\(a\); )?if \(a\.text\) runCommand\(a\.text\); \}|else if \(a\.text\) runCommand\(a\.text\);/,
      (m) => m.includes("micShow")
        ? "else { micShow(talking ? { ...a, paused: true } : a); if (a.text && !talking) runCommand(a.text); }"
        : "else if (a.text && !talking) runCommand(a.text);"],
  ];
  if (!steps.every(([find]) => find.test(t))) { console.log(`[WARN] ${name}: run patch-mic.mjs first - not changed`); problems++; continue; }
  for (const [find, make] of steps) t = t.replace(find, make);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`[ok]   ${name}`);
}
console.log(problems ? `\nFinished with ${problems} warning(s).` : "\nDone. Commit, push, pull on the Pi, restart python app.py and refresh the page.");

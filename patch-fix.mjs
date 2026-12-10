#!/usr/bin/env node
// patch-fix.mjs: (1) fixes the "SSL: HTTP_REQUEST" error, (2) adds .gitignore and stops tracking junk files.
// Run in the project folder:  node patch-fix.mjs      Safe to run twice.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));

const SERVER = String.raw`# [patch-fix] http-redirect: one port serves https, and plain http:// links are sent there
def _install_https_server(cert, key):
    import re
    import socket
    import ssl
    from gevent import pywsgi

    class Server(pywsgi.WSGIServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, certfile=cert, keyfile=key, **kwargs)

        def wrap_socket_and_handle(self, sock, address):
            try:
                sock.settimeout(30)
                first = sock.recv(1, socket.MSG_PEEK)                # TLS always starts with byte 0x16
                if first != b"\x16":
                    if first:
                        _to_https(sock)
                    sock.close()
                    return None
                sock.settimeout(None)
                return super().wrap_socket_and_handle(sock, address)
            except (ssl.SSLError, OSError):                          # browser has not accepted the certificate yet
                sock.close()
                return None

    def _to_https(sock):
        text = sock.recv(4096).decode("latin-1")
        line = re.match(r"[A-Z]+ (/[^\s]*) HTTP/", text)
        host = re.search(r"(?im)^Host:[ \t]*([\w.\-\[\]:]+)[ \t]*\r?$", text)
        if line and host:
            sock.sendall(("HTTP/1.1 302 Found\r\nLocation: https://%s%s\r\n"
                          "Content-Length: 0\r\nConnection: close\r\n\r\n" % (host.group(1), line.group(1))).encode("latin-1"))

    pywsgi.WSGIServer = Server


`;

const IGNORE = [
  "# Python environments (app.py recreates them)", ".venv/", "__pycache__/", "*.pyc",
  "# patch backups", "*.bak",
  "# downloaded speech model", "vosk-model-*/", ".vosk-download/",
  "# created while the apps run (stays on that machine)", "certs/", "registered_items.json", "Facial_recog/faces/",
];

let problems = 0;
const warn = (m) => { console.log("  [WARN] " + m); problems++; };

console.log("HTTPS server");
for (const app of ["Object_Detection", "Facial_recog"]) {
  const file = path.join(root, app, "app.py");
  if (!fs.existsSync(file)) { warn(`${app}/app.py not found`); continue; }
  const raw = fs.readFileSync(file, "utf8"), crlf = raw.includes("\r\n");
  let t = raw.replace(/\r\n/g, "\n");
  if (t.includes("[patch-fix] http-redirect")) { console.log(`  [skip] ${app} (already patched)`); continue; }
  const oldLine = "        pywsgi.WSGIServer = functools.partial(pywsgi.WSGIServer, certfile=cert, keyfile=key)\n";
  const anchor = "# [patch-mic] https:";
  if (!t.includes(oldLine) || !t.includes(anchor)) { warn(`${app}: run patch-mic.mjs first - not changed`); continue; }
  t = t.replace(oldLine, () => "        _install_https_server(cert, key)\n")
       .replace("        from gevent import pywsgi\n        _install_https_server", () => "        _install_https_server")
       .replace("        import functools\n", "")
       .replace(anchor, () => SERVER + anchor);
  fs.writeFileSync(file, crlf ? t.replace(/\n/g, "\r\n") : t);
  console.log(`  [ok]   ${app}: http:// now redirects to https://, certificate noise silenced`);
}

console.log(".gitignore");
const gi = path.join(root, ".gitignore");
const have = fs.existsSync(gi) ? fs.readFileSync(gi, "utf8") : "";
const missing = IGNORE.filter((l) => !have.split(/\r?\n/).includes(l));
if (missing.some((l) => !l.startsWith("#"))) {
  fs.writeFileSync(gi, have + (have && !have.endsWith("\n") ? "\n" : "") + missing.join("\n") + "\n");
  console.log("  [ok]   .gitignore written");
} else console.log("  [skip] .gitignore (already complete)");

const git = (args, input) => execFileSync("git", args, {
  cwd: root, input, encoding: "utf8", maxBuffer: 1 << 28, env: { ...process.env, GIT_LITERAL_PATHSPECS: "1" },
});
try {
  const tracked = git(["ls-files", "-z", "-c", "-i", "--exclude-from=.gitignore"]);
  const n = tracked.split("\0").filter(Boolean).length;
  if (n) {
    git(["rm", "--cached", "-q", "--pathspec-from-file=-", "--pathspec-file-nul"], tracked);
    console.log(`  [ok]   ${n} files removed from git (they stay on this computer's disk)`);
  } else console.log("  [skip] no ignored files are tracked");
} catch (e) {
  warn("could not update git: " + (e.stderr || e.message).toString().trim());
}

console.log(problems ? `\nFinished with ${problems} warning(s).`
  : '\nDone. Now:  git add -A  &&  git commit -m "ignore venv, fix https"  &&  git push\nOn the Pi, follow the pull steps from the chat (a plain git pull is not enough this time).');

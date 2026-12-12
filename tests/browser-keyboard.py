"""Exercise the viewer keyboard handler with the real DOM in hosted Chrome."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

WEB = Path(__file__).resolve().parents[1] / "web"
APP_TAG = '<script src="js/app.js"></script>'
PROBE = """<script>
const orbit = document.getElementById("auto-orbit");
const select = document.getElementById("scene-select");
function space(target, repeat = false) {
    return target.dispatchEvent(new KeyboardEvent("keydown", {
        code: "Space", key: " ", bubbles: true, cancelable: true, repeat,
    }));
}
select.focus();
const original = orbit.checked;
const controlAccepted = space(select) && orbit.checked === original;
select.blur();
const shortcutHandled = !space(document.body) && orbit.checked !== original;
space(document.body, true);
const repeatIgnored = orbit.checked !== original;
const result = document.createElement("p");
result.id = "keyboard-verification";
result.textContent = controlAccepted && shortcutHandled && repeatIgnored
  ? "Lumen keyboard PASS" : "Lumen keyboard FAIL: " +
    [controlAccepted, shortcutHandled, repeatIgnored].join(",");
document.body.prepend(result);
</script>"""


def main(browser):
    with TemporaryDirectory(prefix="lumen-browser-") as tmp:
        root = Path(tmp)
        shutil.copytree(WEB, root / "site")
        index = root / "site" / "index.html"
        source = index.read_text(encoding="utf-8")
        if source.count(APP_TAG) != 1:
            raise SystemExit("Expected exactly one viewer script")
        index.write_text(source.replace(APP_TAG, APP_TAG + PROBE), encoding="utf-8")
        handler = partial(SimpleHTTPRequestHandler, directory=root / "site")
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                result = subprocess.run(
                    [browser, "--headless", "--no-sandbox", "--disable-gpu",
                     "--disable-background-networking", "--no-first-run",
                     f"--user-data-dir={root / 'profile'}", "--dump-dom",
                     f"http://127.0.0.1:{server.server_port}/"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
            finally:
                server.shutdown()
                worker.join()
        if '<p id="keyboard-verification">Lumen keyboard PASS</p>' not in result.stdout:
            line = next((line.strip() for line in result.stdout.splitlines()
                         if '<p id="keyboard-verification">' in line), "No browser result")
            raise SystemExit(line)
        print("Lumen keyboard: focused control, normal shortcut, and repeat verified")


if __name__ == "__main__":
    main(sys.argv[1])

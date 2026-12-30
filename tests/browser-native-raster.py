"""Exercise generated native receipt, channel changes and keyboard in real Chrome."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
APP = '<script src="js/native.js"></script>'
PROBE = """<script>
window.addEventListener("lumen-native-ready",()=>{
 const $=id=>document.getElementById(id);
 const scene=$("scene"), channel=$("channel"), canvas=$("image");
 const initial=scene.options.length===5 && scene.value==="2" &&
 $("coordinate").textContent==="8, 6" && $("opacity").textContent==="0.6250" && $("depth").textContent==="8.0000";
 channel.value="opacity"; channel.dispatchEvent(new Event("change"));
 const alpha=canvas.getContext("2d").getImageData(8,6,1,1).data;
 const channelOk=alpha[0]===159 && alpha[1]===159 && alpha[2]===159;
 const handled=!canvas.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft",cancelable:true,bubbles:true}));
 const keyboard=handled && $("coordinate").textContent==="7, 6";
 scene.value="0";scene.dispatchEvent(new Event("change"));channel.value="rgb";channel.dispatchEvent(new Event("change"));
 const white=canvas.getContext("2d").getImageData(7,6,1,1).data;
 const empty=white[0]===255 && white[1]===255 && white[2]===255 && $("opacity").textContent==="0.0000" && $("depth").textContent==="0.0000";
 const layout=document.documentElement.scrollWidth<=window.innerWidth;
 const p=document.createElement("p");p.id="native-test";p.textContent=initial&&channelOk&&keyboard&&empty&&layout?"PASS":"FAIL "+[initial,channelOk,keyboard,empty,layout].join(",");
 document.body.prepend(p);
});
</script>"""


def main(browser, receipt):
    with TemporaryDirectory(prefix="lumen-native-browser-") as tmp:
        root=Path(tmp)
        site=root/"site"
        shutil.copytree(ROOT/"web",site)
        shutil.copy2(receipt,site/"native-raster.json")
        path=site/"native.html"
        source=path.read_text()
        if source.count(APP)!=1:
            raise RuntimeError("Expected one native viewer script")
        path.write_text(source.replace(APP,PROBE+APP))
        handler=partial(SimpleHTTPRequestHandler,directory=site)
        with ThreadingHTTPServer(("127.0.0.1",0),handler) as server:
            worker=Thread(target=server.serve_forever,daemon=True)
            worker.start()
            try:
                def render(size, label):
                    return subprocess.check_output([browser,"--headless","--no-sandbox","--disable-gpu","--disable-background-networking","--no-first-run","--virtual-time-budget=5000",f"--window-size={size}",f"--user-data-dir={root/label}","--dump-dom",f"http://127.0.0.1:{server.server_port}/native.html"],text=True,stderr=subprocess.DEVNULL,timeout=30)
                for size in ("1280,720","390,844"):
                    dom=render(size,size)
                    if '<p id="native-test">PASS</p>' not in dom:
                        raise RuntimeError(next((line for line in dom.splitlines() if 'id="native-test"' in line),"Missing browser verification"))
                (site/"native-raster.json").unlink()
                missing=render("1280,720","unavailable")
                if "Native receipt unavailable." not in missing or 'id="workspace" hidden=""' not in missing:
                    raise RuntimeError("Missing receipt did not fail closed")
            finally:
                server.shutdown()
                worker.join()
    print("Native raster browser PASS: desktop, mobile, channel, keyboard, empty, missing receipt")


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))

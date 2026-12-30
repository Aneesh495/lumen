"use strict";
(async function () {
    const $ = id => document.getElementById(id);
    const scene = $("scene"), channel = $("channel"), canvas = $("image");
    const status = $("status"), workspace = $("workspace");
    let receipt, x = 8, y = 6;
    const fmt = v => v.toFixed(4);
    function heat(value) {
        return [Math.round(255*value), Math.round(170*value), Math.round(255*(1-value))];
    }
    function draw() {
        const row = receipt.scenes[Number(scene.value)], mode = channel.value;
        const ctx = canvas.getContext("2d"), image = ctx.createImageData(receipt.width, receipt.height);
        for (let i=0;i<row.pixels.length;i++) {
            const p=row.pixels[i];
            let rgb = mode==="rgb" ? p.slice(0,3).map(v=>Math.round(v*255)) :
                mode==="opacity" ? [p[3]*255,p[3]*255,p[3]*255] : p[3]===0 ? [0,0,0] : heat(p[4]/10);
            image.data.set([...rgb,255],i*4);
        }
        ctx.putImageData(image,0,0);
        $("legend").textContent=mode==="rgb"?"RGB with the chosen background. Click or use arrow keys to inspect.":mode==="opacity"?"Black = transparent, white = opaque.":"Black = no contribution; violet through amber = 0 to 10 depth.";
        $("counts").textContent=row.visible+" visible splats / "+row.instances+" tile instances (4 x 3 pixels).";
        inspect();
    }
    function inspect() {
        const p=receipt.scenes[Number(scene.value)].pixels[y*receipt.width+x];
        $("coordinate").textContent=x+", "+y;
        ["red","green","blue","opacity","depth"].forEach((name,i)=>$(name).textContent=fmt(p[i]));
        $("reticle").style.left=(x/receipt.width*100)+"%";
        $("reticle").style.top=(y/receipt.height*100)+"%";
        canvas.setAttribute("aria-label","Rendered pixel "+x+", "+y+". Use arrow keys to move.");
    }
    function validate(data) {
        if (data.schema!==1 || data.width!==17 || data.height!==13 || data.scenes?.length!==5 || data.nativePixels!==2210 || data.scalars!==11050) throw Error("Unexpected receipt schema");
        for (const row of data.scenes) {
            if (typeof row.name!=="string" || !Number.isInteger(row.visible) || !Number.isInteger(row.instances) || row.pixels?.length!==221 || !row.pixels.every(p=>p.length===5&&p.every(Number.isFinite))) throw Error("Malformed receipt");
        }
        return data;
    }
    try {
        const response=await fetch("native-raster.json");
        if(!response.ok) throw Error("Receipt unavailable");
        receipt=validate(await response.json());
        receipt.scenes.forEach((row,i)=>scene.add(new Option(row.name,String(i))));
        scene.value="2";
        scene.onchange=channel.onchange=draw;
        canvas.addEventListener("click",event=>{
            const rect=canvas.getBoundingClientRect();
            x=Math.min(receipt.width-1,Math.max(0,Math.floor((event.clientX-rect.left)/rect.width*receipt.width)));
            y=Math.min(receipt.height-1,Math.max(0,Math.floor((event.clientY-rect.top)/rect.height*receipt.height)));
            inspect();
        });
        canvas.addEventListener("keydown",event=>{
            const delta={ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[event.key];
            if(!delta)return;
            event.preventDefault();
            x=Math.min(receipt.width-1,Math.max(0,x+delta[0]));
            y=Math.min(receipt.height-1,Math.max(0,y+delta[1]));inspect();
        });
        workspace.hidden=false;draw();
        status.textContent=receipt.nativePixels.toLocaleString()+" native pixel checks / "+receipt.scalars.toLocaleString()+" independently verified channel values";
        window.dispatchEvent(new Event("lumen-native-ready"));
    } catch (error) {
        status.textContent="Native receipt unavailable. The verified browser preview remains accessible.";
        workspace.hidden=true;
    }
})();

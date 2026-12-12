const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

class Element {
    constructor(isControl = false) {
        this.isControl = isControl;
        this.checked = true;
    }

    addEventListener() {}
    getContext() { return {}; }
    getBoundingClientRect() { return { width: 800, height: 600 }; }
    closest() { return this.isControl ? this : null; }
}

function load() {
    const elements = new Map();
    const handlers = new Map();
    const document = {
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, new Element(id === "auto-orbit"));
            return elements.get(id);
        },
        querySelectorAll() { return []; },
    };
    const window = { addEventListener: (name, fn) => handlers.set(name, fn) };
    const code = fs.readFileSync(path.join(__dirname, "../web/js/app.js"), "utf8");
    vm.runInNewContext(code, { window, document, Element, performance, requestAnimationFrame() {} });
    const orbit = document.getElementById("auto-orbit");

    function space(target, fields = {}) {
        const event = {
            code: "Space", target, defaultPrevented: false,
            preventDefault() { this.defaultPrevented = true; },
            ...fields,
        };
        handlers.get("keydown")(event);
        return event.defaultPrevented;
    }

    return { space, orbit };
}

test("space on a focused control keeps its native action", () => {
    const { space, orbit } = load();
    assert.equal(space(new Element(true)), false);
    assert.equal(orbit.checked, true);
});

test("a held shortcut toggles orbit once, not once per repeat", () => {
    const { space, orbit } = load();
    const body = new Element();
    assert.equal(space(body), true);
    assert.equal(orbit.checked, false);
    space(body, { repeat: true });
    assert.equal(orbit.checked, false);
});

test("modified space leaves orbit unchanged", () => {
    const { space, orbit } = load();
    assert.equal(space(new Element(), { shiftKey: true }), false);
    assert.equal(orbit.checked, true);
});

const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function browser() {
    const popup = {style: {display: "none"}};
    const context = vm.createContext({
        console, setTimeout, clearTimeout,
        onUiUpdate() {},
        gradioApp: () => ({querySelector: selector => selector.includes(".sideInfo") ? {style: {}} : popup}),
        getTextAreaIdentifier: () => "txt2img p",
    });
    for (const file of ["__globals.js", "_utils.js", "_result.js", "tagAutocomplete.js"]) {
        vm.runInContext(fs.readFileSync(path.join(__dirname, "../javascript", file), "utf8"), context, {filename: file});
    }
    context.TAC_CFG = {
        activeIn: {global: true, txt2img: true, negativePrompts: true},
        alias: {}, translation: {}, extra: {}, wcWrap: "__",
        frequencySort: true, showAllResults: true, keymap: {Close: "Escape"}, delayTime: 0,
    };
    context.allTags = [["half-closed_eyes", "0", "100"], ["blue_eyes", "0", "89"]];
    context.calculateUsageBias = () => 1;
    context.getUseCounts = async () => [];
    context.addResultsToList = (_, results) => { popup.first = results[0]?.text; };
    context.createResultsDiv = () => popup;
    context.updateRuby = () => {};
    const handlers = {};
    const area = {
        value: "", isConnected: true, parentNode: {insertBefore() {}},
        classList: {add() {}, contains: () => false}, closest: () => null, matches: () => false,
        addEventListener(type, fn) { (handlers[type] ??= []).push(fn); },
        emit(type, event) { handlers[type]?.forEach(fn => fn(event)); }
    };
    context.addAutocompleteToArea(area);
    area.emit("focus");
    const query = text => context.autocomplete(area, area.value = text);
    return {area, context, popup, query};
}

test("repeated prompt notification preserves half-closed_eyes, a comma dismisses it", async () => {
    const {popup, query} = browser();
    await query("half");
    assert.equal(popup.first, "half-closed_eyes");
    await query("half");
    assert.equal(popup.style.display, "flex");
    await query("half,");
    assert.equal(popup.style.display, "none");
});

test("an obsolete frequency reply cannot overwrite a newer search or reopen after Escape", async () => {
    const {context, area, popup, query} = browser();
    let release;
    context.getUseCounts = () => new Promise(resolve => { release = resolve; });
    const old = query("hal");
    await new Promise(setImmediate);
    context.getUseCounts = async () => [];
    await query("blue");
    area.emit("keydown", {key: "Escape", preventDefault() {}, stopPropagation() {}});
    assert.equal(popup.style.display, "none");
    release([]);
    await old;
    assert.equal(popup.style.display, "none");
    assert.equal(popup.first, "blue_eyes");
});

test("Escape before the debounce delay cancels the scheduled query", async () => {
    const {area, popup, context} = browser();
    context.TAC_CFG.delayTime = 15;
    area.value = "half";
    area.emit("input", {inputType: "insertText"});
    area.emit("keydown", {key: "Escape"});
    await new Promise(resolve => setTimeout(resolve, 40));
    assert.equal(popup.style.display, "none");
});

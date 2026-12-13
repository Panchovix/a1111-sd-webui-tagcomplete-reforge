// Utility functions to select text areas the script should work on,
// including third party options.
// Supported third party options so far:
// - Dataset Tag Editor

// Core text area selectors
const core = [
    "#txt2img_prompt textarea",
    "#img2img_prompt textarea",
    "#video_prompt textarea",
    "#audio_prompt textarea",
    "#txt2img_neg_prompt textarea",
    "#img2img_neg_prompt textarea",
    "#video_neg_prompt textarea",
    "#audio_neg_prompt textarea",
    ".prompt textarea",
    "#txt2img_edit_style_prompt textarea",
    "#txt2img_edit_style_neg_prompt textarea",
    "#img2img_edit_style_prompt textarea",
    "#img2img_edit_style_neg_prompt textarea"
];

// Third party text area selectors
const thirdParty = {
    "dataset-tag-editor": {
        "base": "#tab_dataset_tag_editor_interface",
        "hasIds": false,
        "selectors": [
            "Caption of Selected Image",
            "Interrogate Result",
            "Edit Caption",
            "Edit Tags"
        ]
    },
    "image browser": {
        "base": "#tab_image_browser",
        "hasIds": false,
        "selectors": [
            "Filename keyword search",
            "EXIF keyword search"
        ]
    },
    "tab_tagger": {
        "base": "#tab_tagger",
        "hasIds": false,
        "selectors": [
            "Additional tags (split by comma)",
            "Exclude tags (split by comma)"
        ]
    },
    "reforge-tagger": {
        "base": "#tab_reforge_tagger_tab",
        "hasIds": false,
        "onDemand": true,
        "onDemandType": "tab",
        "selectors": [
            "Keep tags (always keep if detected)",
            "Exclude tags (comma-separated)",
            "Additional tags"
        ]
    },
    "reforge-tagger-ids": {
        "base": "#tab_reforge_tagger",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "tab",
        "selectors": [
            "#reforge_tagger_additional_tags textarea",
            "#reforge_tagger_exclude_tags textarea"
        ]
    },
    "tiled-diffusion-t2i": {
        "base": "#txt2img_script_container",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "accordion",
        "selectors": [
            "[id^=MD-t2i][id$=prompt] textarea",
            "[id^=MD-t2i][id$=prompt] input[type='text']"
        ]
    },
    "tiled-diffusion-i2i": {
        "base": "#img2img_script_container",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "accordion",
        "selectors": [
            "[id^=MD-i2i][id$=prompt] textarea",
            "[id^=MD-i2i][id$=prompt] input[type='text']"
        ]
    },
    "adetailer-t2i": {
        "base": "#txt2img_script_container",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "accordion",
        "selectors": [
            "[id^=script_txt2img_adetailer_ad_prompt] textarea",
            "[id^=script_txt2img_adetailer_ad_negative_prompt] textarea"
        ]
    },
    "adetailer-i2i": {
        "base": "#img2img_script_container",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "accordion",
        "selectors": [
            "[id^=script_img2img_adetailer_ad_prompt] textarea",
            "[id^=script_img2img_adetailer_ad_negative_prompt] textarea"
        ]
    },
    "deepdanbooru-object-recognition": {
        "base": "#tab_deepdanboru_object_recg_tab",
        "hasIds": false,
        "selectors": [
            "Found tags",
        ]
    },
    "TIPO": {
        "base": "#tab_txt2img",
        "hasIds": false,
        "selectors": [
            "Tag Prompt"
        ]
    },
    "forge-neo-json-builder-t2i-static": {
        "base": "#txt2img_json_builder .jb-side",
        "hasIds": true,
        "selectors": [
            "#jb-sum-caption",
            "#jb-sum-meta",
            "#jb-sum-extra",
        ]
    },
    "forge-neo-json-builder-i2i-static": {
        "base": "#img2img_json_builder .jb-side",
        "hasIds": true,
        "selectors": [
            "#jb-sum-caption",
            "#jb-sum-meta",
            "#jb-sum-extra",
        ]
    },
    "forge-neo-json-builder-t2i-dynamic": {
        "base": "#txt2img_json_builder .jb-list",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "list",
        "selectors": [
            ".jb-item-caption"
        ]
    },
    "forge-neo-json-builder-i2i-dynamic": {
        "base": "#img2img_json_builder .jb-list",
        "hasIds": true,
        "onDemand": true,
        "onDemandType": "list",
        "selectors": [
            ".jb-item-caption"
        ]
    }
}

function findMatchingThirdPartyTextAreas(base, selectors) {
    if (!base) return [];
    let allTextAreas = [...base.querySelectorAll("textarea, input[type='text']")];
    return allTextAreas.filter(ta => {
        if ([...(ta.parentElement?.childNodes || [])].some(x => selectors.includes(x.innerText?.trim?.() || x.innerText))) {
            return true;
        }
        const lbl = ta.closest("label") || ta.closest(".gradio-textbox");
        return Boolean(
            lbl && [...lbl.querySelectorAll("[data-testid='block-info'], span")].some(x => selectors.includes(x.textContent?.trim()))
        );
    });
}

function getTextAreas() {
    // First get all core text areas
    let textAreas = [...gradioApp().querySelectorAll(core.join(", "))];

    for (const [key, entry] of Object.entries(thirdParty)) {
        if (entry.hasIds) { // If the entry has proper ids, we can just select them
            textAreas = textAreas.concat([...gradioApp().querySelectorAll(entry.selectors.join(", "))]);
        } else { // Otherwise, we have to find the text areas by their adjacent labels
            let base = gradioApp().querySelector(entry.base);

            // Safety check
            if (!base) continue;

            let matchingTextAreas = findMatchingThirdPartyTextAreas(base, entry.selectors);
            textAreas = textAreas.concat(matchingTextAreas);
        }
    }

    return [...new Set(textAreas)];
}

function addOnDemandObservers(setupFunction) {
    if (typeof onElementMounted === "function") {
        onElementMounted(core.join(", "), (el) => setupFunction(el));
        for (const [key, entry] of Object.entries(thirdParty)) {
            if (entry.hasIds) {
                if (entry.selectors?.length) {
                    onElementMounted(entry.selectors.join(", "), (el) => setupFunction(el));
                }
            } else if (entry.base) {
                onElementMounted(`${entry.base} textarea, ${entry.base} input[type='text']`, () => {
                    const b = gradioApp().querySelector(entry.base);
                    if (b) findMatchingThirdPartyTextAreas(b, entry.selectors).forEach(x => setupFunction(x));
                });
            }
        }
        return;
    }

    for (const [key, entry] of Object.entries(thirdParty)) {
        if (!entry.onDemand) continue;

        let base = gradioApp().querySelector(entry.base);
        if (!base) continue;

        // Depending on type, we either observe the base element
        // or need to find accordions inside it first
        let observerBaseItems = entry.onDemandType === "accordion"
            ? [...base?.querySelectorAll(".gradio-accordion")]
            : [base];

        if (!observerBaseItems) continue;

        observerBaseItems.forEach(acc => {
            let accObserver = new MutationObserver((mutationList, observer) => {
                for (const mutation of mutationList) {
                    if (mutation.type === "childList") {
                        let newChildren = mutation.addedNodes;
                        if (!newChildren) {
                            accObserver.disconnect();
                            continue;
                        }

                        newChildren.forEach(child => {
                            if (child.nodeType === 1 && (child.classList?.contains("gradio-accordion") || child.querySelector?.(".gradio-accordion"))) {
                                let newAccordions = [...child.querySelectorAll(".gradio-accordion")];
                                newAccordions.forEach(nAcc => accObserver.observe(nAcc, { childList: true }));
                            }
                        });

                        if (entry.hasIds) { // If the entry has proper ids, we can just select them
                            [...gradioApp().querySelectorAll(entry.selectors.join(", "))].forEach(x => setupFunction(x));
                        } else { // Otherwise, we have to find the text areas by their adjacent labels
                            let base = gradioApp().querySelector(entry.base);

                            // Safety check
                            if (!base) continue;

                            let matchingTextAreas = findMatchingThirdPartyTextAreas(base, entry.selectors);
                            matchingTextAreas.forEach(x => setupFunction(x));
                        }
                    }
                }
            });
            accObserver.observe(acc, { childList: true });
        });
    }
}

const thirdPartyIdSet = new Set();
// Get the identifier for the text area to differentiate between positive and negative
function getTextAreaIdentifier(textArea) {
    let modifier = "";
    if (textArea?.matches?.("#txt2img_prompt textarea")) {
        modifier = ".txt2img.p";
    } else if (textArea?.matches?.("#txt2img_neg_prompt textarea")) {
        modifier = ".txt2img.n";
    } else if (textArea?.matches?.("#img2img_prompt textarea")) {
        modifier = ".img2img.p";
    } else if (textArea?.matches?.("#img2img_neg_prompt textarea")) {
        modifier = ".img2img.n";
    } else if (textArea?.matches?.("#video_prompt textarea")) {
        modifier = ".video.p";
    } else if (textArea?.matches?.("#video_neg_prompt textarea")) {
        modifier = ".video.n";
    } else if (textArea?.matches?.("#audio_prompt textarea")) {
        modifier = ".audio.p";
    } else if (textArea?.matches?.("#audio_neg_prompt textarea")) {
        modifier = ".audio.n";
    } else {
        // If the text area is not a core text area, it must be a third party text area
        // Add it to the set of third party text areas and get its index as a unique identifier
        if (!thirdPartyIdSet.has(textArea))
            thirdPartyIdSet.add(textArea);

        modifier = `.thirdParty.ta${[...thirdPartyIdSet].indexOf(textArea)}`;
    }
    return modifier;
}

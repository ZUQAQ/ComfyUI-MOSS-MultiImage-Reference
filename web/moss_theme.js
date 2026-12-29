// web/moss_theme.js — Global Blender 4.x theme loader, node header styling, and slider fill sync
import { app } from "../../scripts/app.js";
import { getBlenderNodeColors, sliderPercent } from "./moss_theme_tokens.js";

const THEME_URL = new URL("./moss_theme.css", import.meta.url).href;

export function ensureBlenderTheme() {
  if (typeof document === "undefined") return;
  if (!document.querySelector(`link[data-moss-theme="${THEME_URL}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = THEME_URL;
    link.dataset.mossTheme = THEME_URL;
    document.head.prepend(link);
  }
}

export function syncSliderFill(input) {
  if (!input || input.type !== "range") return;
  const min = input.min === "" ? 0 : Number(input.min);
  const max = input.max === "" ? 100 : Number(input.max);
  input.style.setProperty("--bl-pct", sliderPercent(input.value, min, max));
}

function syncAllMossSliders(root = document) {
  if (!root?.querySelectorAll) return;
  const selectors = ".mpm-root input[type='range'], .gc-inline-root input[type='range'], .mrs-root input[type='range'], .mie-root input[type='range'], .mcr-panel input[type='range'], .mcr-cards-panel input[type='range'], .mws input[type='range'], .moss-generation-control input[type='range']";
  for (const el of root.querySelectorAll(selectors)) syncSliderFill(el);
}

if (typeof document !== "undefined") {
  ensureBlenderTheme();
  document.addEventListener("input", ev => {
    if (ev.target?.type === "range") syncSliderFill(ev.target);
  }, true);
  document.addEventListener("change", ev => {
    if (ev.target?.type === "range") syncSliderFill(ev.target);
  }, true);
  if (typeof MutationObserver !== "undefined" && document.body) {
    new MutationObserver(() => syncAllMossSliders()).observe(document.body, { childList: true, subtree: true });
  }
}

app.registerExtension({
  name: "Moss.BlenderTheme",
  nodeCreated() {
    ensureBlenderTheme();
    setTimeout(() => syncAllMossSliders(), 40);
  },
});

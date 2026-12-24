"use strict";
// This script has no calculations. All numbers and sentences are ready in the page, and the script
// only decides what is shown: the tab, the term in the panel, the step of the slider, the theme.

const page = document.documentElement;
const address = new URLSearchParams(location.search); // for example ?tab=risk&theme=dk
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

// --- Before anything is drawn: the theme and the first picture of the opening animation ----------

// Some browsers block the storage for local files. The page then forgets the theme and still works.
function savedTheme() {
  try {
    return localStorage.getItem("theme");
  } catch {
    return null;
  }
}

function saveTheme(theme) {
  try {
    localStorage.setItem("theme", theme);
  } catch {
    // nothing to do
  }
}

page.classList.toggle("dk", (address.get("theme") || savedTheme()) === "dk");
page.classList.toggle("intro", !calm && (address.get("tab") || "overview") === "overview");

// --- When the page is ready ----------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  const all = (selector) => [...document.querySelectorAll(selector)];
  const onClick = (selector, action) => {
    all(selector).forEach((button) => {
      button.addEventListener("click", () => action(button.dataset));
    });
  };

  // The slider: every step has its texts, the widths of the bars and the places of the markers,
  // all prepared in Python. The tabs share one position. Overview has a shorter slider, which stops
  // at its end when the position is beyond it.
  const steps = JSON.parse(document.getElementById("steps").textContent);
  const sliders = all("input.shift");

  function showStep(position) {
    const step = steps[position];
    all("[data-show]").forEach((place) => { place.textContent = step.texts[place.dataset.show]; });
    all("[data-bar]").forEach((bar) => { bar.style.width = step.widths[bar.dataset.bar]; });
    all("[data-at]").forEach((bar) => { bar.classList.toggle("now", bar.dataset.at === position); });
    Object.entries(step.places).forEach(([name, place]) => { page.style.setProperty(name, place); });
    page.dataset.tone = step.tone;
    sliders.forEach((slider) => {
      slider.value = position;
      slider.setAttribute("aria-valuetext", step.texts[slider.dataset.says]);
    });
  }

  // The panel "In plain words": one term is shown, and everything that belongs to it is marked.
  const panel = document.getElementById("explain");
  const terms = all(".term").map((term) => term.id.replace("term-", ""));
  let open = 0;

  function showTerm(name) {
    open = terms.indexOf(name);
    all(".term").forEach((term, place) => { term.hidden = place !== open; });
    all("[data-term]").forEach((place) => {
      place.classList.toggle("on", place.dataset.term === name);
    });
    document.getElementById("place").textContent = `${open + 1} of ${terms.length}`;
    panel.scrollTop = 0;
  }

  // The page moves only if the top of the panel or more than half of it is out of the screen.
  function bringPanel() {
    const { top, bottom, height } = panel.getBoundingClientRect();
    if (top < 0 || Math.min(bottom, innerHeight) - top < height / 2) {
      panel.scrollIntoView({ block: "nearest", behavior: calm ? "auto" : "smooth" });
    }
  }

  // On narrow screens the menu is longer than the screen and scrolls to the open tab.
  function scrollMenu() {
    document.querySelector(".tab[aria-current]")
      .scrollIntoView({ block: "nearest", inline: "center" });
  }

  // The tabs share one panel, so it moves to the tab that is open.
  function openTab(name) {
    const tab = document.getElementById(`tab-${name}`) || document.getElementById("tab-overview");
    all(".page").forEach((other) => { other.hidden = other !== tab; });
    all(".tab").forEach((button) => {
      if (`tab-${button.dataset.tab}` === tab.id) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    });
    scrollMenu();
    tab.querySelector(".grid")?.append(panel);
    showTerm(tab.dataset.start);
    scrollTo(0, 0);
  }

  function labelTheme() {
    const dark = page.classList.contains("dk");
    const button = document.getElementById("theme");
    button.querySelector("span").textContent = dark ? "Light" : "Dark";
    button.setAttribute("aria-label", `Switch to the ${dark ? "light" : "dark"} version`);
  }

  sliders.forEach((slider) => slider.addEventListener("input", () => showStep(slider.value)));
  onClick("button[data-tab]", ({ tab }) => openTab(tab));
  onClick("button[data-term]", ({ term }) => { showTerm(term); bringPanel(); });
  onClick("button[data-move]", ({ move }) => {
    showTerm(terms.at((open + Number(move)) % terms.length));
    bringPanel();
  });
  onClick("#theme", () => {
    page.classList.toggle("dk");
    saveTheme(page.classList.contains("dk") ? "dk" : "lt");
    labelTheme();
  });

  labelTheme();
  showStep(sliders[0].defaultValue);
  openTab(address.get("tab") || "overview");
  document.fonts.ready.then(scrollMenu); // the names in the menu are wider in the right font

  // The opening animation takes 1.1 seconds. Later changes are faster.
  if (page.classList.contains("intro")) {
    setTimeout(() => {
      page.style.setProperty("--time", "1.1s");
      page.classList.remove("intro");
    }, 250);
    setTimeout(() => page.style.removeProperty("--time"), 1500);
  }
});

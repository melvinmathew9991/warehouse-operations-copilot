// Small conveniences only: every page works without JavaScript.
for (const s of document.querySelectorAll("[data-autosubmit]")) s.addEventListener("change", () => s.form.submit());
for (const b of document.querySelectorAll("[data-copy]")) {
  if (!navigator.clipboard) continue;
  b.hidden = false;
  b.addEventListener("click", async () => {
    await navigator.clipboard.writeText(document.getElementById(b.dataset.copy).textContent);
    b.textContent = "Copied";
  });
}
// Back can restore the page exactly as it was left, with the button still disabled.
window.addEventListener("pageshow", () => {
  for (const b of document.querySelectorAll(".ask button")) { b.disabled = false; b.textContent = "Ask"; }
});
for (const f of document.querySelectorAll(".ask")) f.addEventListener("submit", () => {
  const b = f.querySelector("button"); b.disabled = true; b.textContent = "Thinking...";
});

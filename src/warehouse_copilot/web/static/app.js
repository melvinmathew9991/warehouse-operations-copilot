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
for (const f of document.querySelectorAll(".ask")) f.addEventListener("submit", () => {
  const b = f.querySelector("button"); b.disabled = true; b.textContent = "Thinking...";
});

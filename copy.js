"use strict";
if (window.isSecureContext && navigator.clipboard?.writeText) {
  const status = document.querySelector("#copy-status");
  for (const button of document.querySelectorAll(".copy")) {
    const sample = button.closest(".terminal")?.querySelector("code");
    if (!sample) continue;
    button.hidden = false;
    let timeout;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(sample.textContent);
        button.textContent = "Copied";
        status.textContent = "Command copied.";
      } catch {
        button.textContent = "Copy failed";
        status.textContent = "Copy failed. Select the command to copy it manually.";
      }
      clearTimeout(timeout);
      timeout = setTimeout(() => { button.textContent = "Copy"; status.textContent = ""; }, 2400);
    });
  }
}

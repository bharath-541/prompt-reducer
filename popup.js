const form = document.querySelector("#prompt-form");
const input = document.querySelector("#prompt-input");
const output = document.querySelector("#prompt-output");
const copyButton = document.querySelector("#copy-button");
const status = document.querySelector("#status");
const footer = document.querySelector("#footer");
const rateInput = document.querySelector("#compression-rate");
const submitButton = form.querySelector("button[type='submit']");
const API_URL = "http://127.0.0.1:8000";
let pending = false;

function setMessage(message, isError = false) {
  footer.textContent = message;
  footer.dataset.error = String(isError);
  status.textContent = message;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending) return;
  if (!input.value.trim()) {
    setMessage("Enter a prompt to compress.", true);
    input.focus();
    return;
  }
  const prompt = input.value;
  const compressionRate = Number(rateInput.value) / 100;
  if (!Number.isFinite(compressionRate) || compressionRate < 0.1 || compressionRate > 1) {
    setMessage("Target length must be between 10% and 100%.", true);
    return;
  }
  pending = true;
  input.disabled = true;
  rateInput.disabled = true;
  submitButton.disabled = true;
  submitButton.textContent = "Compressing…";
  form.setAttribute("aria-busy", "true");
  output.value = "";
  copyButton.disabled = true;
  copyButton.textContent = "Copy";
  setMessage("Compressing locally with LLMLingua-2…");
  try {
    const response = await fetch(`${API_URL}/compress`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, compression_rate: compressionRate }),
      signal: AbortSignal.timeout(120_000),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = typeof result.detail === "string" ? result.detail : "Invalid prompt or target length.";
      throw new Error(detail);
    }
    if (typeof result.compressed_prompt !== "string") throw new Error("Invalid response from the local backend.");
    output.value = result.compressed_prompt;
    copyButton.disabled = output.value.length === 0;
    const change = result.reduction_percent;
    const description = change >= 0 ? `${change}% shorter` : `${Math.abs(change)}% longer`;
    setMessage(`${result.origin_tokens} → ${result.compressed_tokens} tokens · ${description}.`);
  } catch (error) {
    const message = error.name === "TimeoutError"
      ? "Compression timed out. Try a shorter prompt."
      : error instanceof TypeError
        ? "Backend unavailable. Start it on 127.0.0.1:8000."
        : error.message;
    setMessage(message, true);
  } finally {
    pending = false;
    input.disabled = false;
    rateInput.disabled = false;
    submitButton.disabled = false;
    submitButton.textContent = "Compress prompt";
    form.removeAttribute("aria-busy");
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    if (!pending) form.requestSubmit();
  }
});

copyButton.addEventListener("click", async () => {
  // Capture this result before the asynchronous clipboard request.
  const text = output.value;
  try {
    await navigator.clipboard.writeText(text);
    if (output.value === text) {
      copyButton.textContent = "Copied!";
      status.textContent = "Output copied to clipboard.";
    }
  } catch {
    output.focus();
    output.select();
    setMessage("Copy unavailable. Press Ctrl/Cmd+C to copy the selected output.", true);
  }
});

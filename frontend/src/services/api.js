/**
 * NeuroScan AI API client.
 * Production requests use same-origin Vercel serverless routes.
 * The Hugging Face token must never be exposed to this browser bundle.
 */

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : { error: await response.text() };

  if (!response.ok) {
    throw new Error(payload.error || payload.detail || `Request failed (${response.status}).`);
  }
  return payload;
}

export async function checkHealth() {
  return requestJson("/api/health");
}

export async function predictImage(file) {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson("/api/predict", { method: "POST", body: formData });
}

export async function explainImage(file, targetClass = null) {
  const formData = new FormData();
  formData.append("file", file);
  const query = targetClass === null || targetClass === undefined
    ? ""
    : `?target_class=${encodeURIComponent(targetClass)}`;
  return requestJson(`/api/explain${query}`, { method: "POST", body: formData });
}

export default { checkHealth, predictImage, explainImage };

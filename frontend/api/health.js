import { SPACE_URL } from "./_gradio.js";

export default async function handler(req, res) {
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    return res.status(405).json({ error: "Method Not Allowed" });
  }

  const result = {
    proxy_available: true,
    hf_token_configured: Boolean(process.env.HF_TOKEN),
    space_reachable: false,
    space_status: "unknown",
    available_endpoints: [],
    model_loaded: null,
    device: null,
    checkpoint_epoch: null,
    val_macro_f1: null,
    note: "Gradio endpoint metadata does not prove that model inference or CUDA is currently ready.",
  };

  if (!process.env.HF_TOKEN) {
    result.error = "HF_TOKEN is not configured in the Vercel project environment.";
    return res.status(200).json(result);
  }

  try {
    const response = await fetch(`${SPACE_URL}/gradio_api/info`, {
      headers: { Authorization: `Bearer ${process.env.HF_TOKEN}`, Accept: "application/json" },
      signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) {
      result.space_status = `HTTP ${response.status}`;
      result.error = `Hugging Face Space API returned HTTP ${response.status}.`;
      return res.status(200).json(result);
    }

    const info = await response.json();
    result.space_reachable = true;
    result.space_status = "reachable";
    result.available_endpoints = Object.keys(info.named_endpoints || {});
    result.predict_endpoint_available = Boolean(info.named_endpoints?.["/predict"]);
    result.explain_endpoint_available = Boolean(info.named_endpoints?.["/explain"]);
  } catch (error) {
    result.space_status = "unreachable";
    result.error = error.name === "TimeoutError"
      ? "Hugging Face Space request timed out."
      : `Hugging Face Space is unreachable: ${error.message}`;
  }

  return res.status(200).json(result);
}

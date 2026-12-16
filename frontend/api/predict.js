import { readSingleImage, submitGradioJob, normalizeProbabilities, normalizeConfidence, handleError, jsonError } from "./_gradio.js";

export const config = { api: { bodyParser: false } };

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return jsonError(res, 405, "Method Not Allowed");
  }

  try {
    const image = await readSingleImage(req);
    const output = await submitGradioJob("predict", image);

    // app.py run_classification() exposes six Gradio outputs:
    // [predicted class, confidence text, probabilities, status, heatmap, overlay].
    const [predictedClass, confidenceText, probabilityData] = output;
    if (typeof predictedClass !== "string" || !predictedClass || predictedClass === "Error" ||
        predictedClass.startsWith("File too large:") || predictedClass.startsWith("Failed to decode") ||
        predictedClass.startsWith("Image too small:")) {
      return jsonError(res, 422, predictedClass || "The Space could not classify this image.", "IMAGE_REJECTED");
    }

    const probabilities = normalizeProbabilities(probabilityData);
    const confidence = normalizeConfidence(confidenceText);

    return res.status(200).json({
      predicted_class: predictedClass,
      confidence,
      probabilities,
      model_name: "ResNet50BrainTumor",
      disclaimer: "Educational research prototype only. Not for diagnosis or treatment decisions.",
    });
  } catch (error) {
    return handleError(res, error);
  }
}

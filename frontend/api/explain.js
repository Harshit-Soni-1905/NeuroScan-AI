import {
  readSingleImage,
  submitGradioJob,
  normalizeProbabilities,
  normalizeConfidence,
  gradioImageToBase64,
  handleError,
  jsonError,
} from "./_gradio.js";

export const config = { api: { bodyParser: false } };

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return jsonError(res, 405, "Method Not Allowed");
  }

  try {
    const image = await readSingleImage(req);
    const output = await submitGradioJob("explain", image);

    // app.py run_explanation() exposes eight outputs:
    // [class, confidence %, class index, probabilities, target class,
    //  heatmap Image, overlay Image, status].
    const [
      predictedClass,
      confidenceText,
      predictedClassIndex,
      probabilityData,
      targetClassExplained,
      heatmapOutput,
      overlayOutput,
      statusText,
    ] = output;

    if (typeof predictedClass !== "string" || !predictedClass || predictedClass === "Error" ||
        predictedClass.startsWith("File too large:") || predictedClass.startsWith("Failed to decode") ||
        predictedClass.startsWith("Image too small:")) {
      return jsonError(res, 422, predictedClass || statusText || "The Space could not explain this image.", "IMAGE_REJECTED");
    }

    const probabilities = normalizeProbabilities(probabilityData);
    const confidence = normalizeConfidence(confidenceText);
    const classIndex = Number(predictedClassIndex);
    if (!Number.isInteger(classIndex) || classIndex < 0 || classIndex > 2) {
      return jsonError(res, 502, "Inference returned an invalid predicted class index.", "INVALID_CLASS_INDEX");
    }

    const [heatmapBase64, overlayBase64] = await Promise.all([
      gradioImageToBase64(heatmapOutput),
      gradioImageToBase64(overlayOutput),
    ]);

    return res.status(200).json({
      predicted_class: predictedClass,
      predicted_class_index: classIndex,
      confidence,
      probabilities,
      model_name: "ResNet50BrainTumor",
      target_class_explained: targetClassExplained || predictedClass,
      heatmap_base64: heatmapBase64,
      overlay_base64: overlayBase64,
      disclaimer: "Educational research prototype only. Not for diagnosis or treatment decisions.",
    });
  } catch (error) {
    return handleError(res, error);
  }
}

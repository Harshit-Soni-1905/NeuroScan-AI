import Busboy from "busboy";

export const SPACE_URL = "https://harshitsoni1905-neuroscan-inference.hf.space";
const API_PREFIX = "/gradio_api";
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg"]);

export function jsonError(res, status, error, code) {
  return res.status(status).json({ error, ...(code ? { code } : {}) });
}

export function readSingleImage(req) {
  return new Promise((resolve, reject) => {
    const contentType = req.headers["content-type"] || "";
    if (!contentType.toLowerCase().startsWith("multipart/form-data;")) {
      reject(Object.assign(new Error("Expected multipart/form-data upload."), { statusCode: 415 }));
      return;
    }

    let settled = false;
    let totalBytes = 0;
    let fileCount = 0;
    let fileInfo = null;
    const chunks = [];

    const finish = (error, value) => {
      if (settled) return;
      settled = true;
      error ? reject(error) : resolve(value);
    };

    let bb;
    try {
      bb = Busboy({
        headers: req.headers,
        limits: { files: 1, fields: 5, parts: 6, fileSize: MAX_UPLOAD_BYTES },
      });
    } catch (error) {
      finish(Object.assign(new Error("Malformed multipart upload."), { statusCode: 400 }));
      return;
    }

    bb.on("file", (fieldName, stream, info) => {
      fileCount += 1;
      if (fieldName !== "file" || fileCount !== 1) {
        stream.resume();
        finish(Object.assign(new Error("Upload exactly one image in the 'file' field."), { statusCode: 400 }));
        return;
      }
      fileInfo = info;
      stream.on("data", (chunk) => {
        totalBytes += chunk.length;
        if (totalBytes > MAX_UPLOAD_BYTES) {
          finish(Object.assign(new Error("Image exceeds the 10 MB limit."), { statusCode: 413 }));
          stream.resume();
          return;
        }
        chunks.push(chunk);
      });
      stream.on("limit", () => {
        finish(Object.assign(new Error("Image exceeds the 10 MB limit."), { statusCode: 413 }));
      });
      stream.on("error", (error) => finish(error));
    });

    bb.on("filesLimit", () => finish(Object.assign(new Error("Upload only one image."), { statusCode: 400 })));
    bb.on("partsLimit", () => finish(Object.assign(new Error("Too many multipart fields."), { statusCode: 400 })));
    bb.on("error", (error) => finish(error));
    bb.on("finish", () => {
      if (settled) return;
      if (!fileInfo || fileCount !== 1) {
        finish(Object.assign(new Error("No image file was uploaded."), { statusCode: 400 }));
        return;
      }
      const mimeType = (fileInfo.mimeType || "").toLowerCase();
      if (!ALLOWED_MIME_TYPES.has(mimeType)) {
        finish(Object.assign(new Error("Unsupported image type. Upload PNG or JPEG."), { statusCode: 415 }));
        return;
      }
      finish(null, {
        buffer: Buffer.concat(chunks),
        filename: (fileInfo.filename || "upload").replace(/[^\w.-]/g, "_").slice(0, 120) || "upload",
        mimeType,
      });
    });

    req.on("error", (error) => finish(error));
    req.pipe(bb);
  });
}

export async function submitGradioJob(endpoint, image) {
  const token = process.env.HF_TOKEN;
  if (!token) {
    throw Object.assign(new Error("Server configuration error: HF_TOKEN is not configured in Vercel."), {
      statusCode: 500,
      code: "MISSING_HF_TOKEN",
    });
  }

  const authHeaders = { Authorization: `Bearer ${token}` };
  const uploadForm = new FormData();
  uploadForm.append("files", new Blob([image.buffer], { type: image.mimeType }), image.filename);

  const uploadResponse = await fetch(`${SPACE_URL}${API_PREFIX}/upload`, {
    method: "POST",
    headers: authHeaders,
    body: uploadForm,
    signal: AbortSignal.timeout(20000),
  });
  if (!uploadResponse.ok) {
    const detail = (await uploadResponse.text()).slice(0, 1000);
    throw Object.assign(new Error(`Hugging Face upload failed (${uploadResponse.status}). ${detail}`), {
      statusCode: 502,
      code: "HF_UPLOAD_FAILED",
    });
  }

  const uploadPaths = await uploadResponse.json();
  const uploadedPath = Array.isArray(uploadPaths) ? uploadPaths[0] : null;
  if (typeof uploadedPath !== "string" || !uploadedPath) {
    throw Object.assign(new Error("Hugging Face upload did not return a file path."), {
      statusCode: 502,
      code: "INVALID_HF_UPLOAD_RESPONSE",
    });
  }

  const callResponse = await fetch(`${SPACE_URL}${API_PREFIX}/call/${endpoint}`, {
    method: "POST",
    headers: { ...authHeaders, "Content-Type": "application/json" },
    body: JSON.stringify({
      data: [{ path: uploadedPath, meta: { _type: "gradio.FileData" } }],
    }),
    signal: AbortSignal.timeout(20000),
  });
  if (!callResponse.ok) {
    const detail = (await callResponse.text()).slice(0, 1000);
    throw Object.assign(new Error(`Hugging Face ${endpoint} request failed (${callResponse.status}). ${detail}`), {
      statusCode: 502,
      code: "HF_CALL_FAILED",
    });
  }

  const callData = await callResponse.json();
  if (!callData?.event_id || typeof callData.event_id !== "string") {
    throw Object.assign(new Error("Hugging Face did not return an inference event ID."), {
      statusCode: 502,
      code: "INVALID_HF_EVENT",
    });
  }

  const eventUrl = `${SPACE_URL}${API_PREFIX}/call/${endpoint}/${encodeURIComponent(callData.event_id)}`;
  const eventResponse = await fetch(eventUrl, {
    method: "GET",
    headers: { ...authHeaders, Accept: "text/event-stream" },
    signal: AbortSignal.timeout(110000),
  });
  if (!eventResponse.ok) {
    const detail = (await eventResponse.text()).slice(0, 1000);
    throw Object.assign(new Error(`Hugging Face inference stream failed (${eventResponse.status}). ${detail}`), {
      statusCode: 502,
      code: "HF_EVENT_FAILED",
    });
  }

  const eventText = await eventResponse.text();
  const events = parseSSE(eventText);
  const failed = events.find((event) => event.event === "error");
  if (failed) {
    throw Object.assign(new Error(safeGradioError(failed.data)), {
      statusCode: 502,
      code: "GRADIO_INFERENCE_ERROR",
    });
  }
  const complete = events.find((event) => event.event === "complete");
  if (!complete) {
    throw Object.assign(new Error("Hugging Face inference did not return a completed result."), {
      statusCode: 504,
      code: "HF_INFERENCE_TIMEOUT",
    });
  }

  let output;
  try {
    output = JSON.parse(complete.data);
  } catch {
    throw Object.assign(new Error("Hugging Face returned malformed inference data."), {
      statusCode: 502,
      code: "INVALID_HF_RESULT",
    });
  }
  if (!Array.isArray(output)) {
    throw Object.assign(new Error("Hugging Face returned an unexpected result format."), {
      statusCode: 502,
      code: "INVALID_HF_RESULT",
    });
  }
  return output;
}

function parseSSE(source) {
  const events = [];
  let eventName = "message";
  let dataLines = [];
  for (const line of source.split(/\r?\n/)) {
    if (line.startsWith("event:")) eventName = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    else if (line === "") {
      if (dataLines.length) events.push({ event: eventName, data: dataLines.join("\n") });
      eventName = "message";
      dataLines = [];
    }
  }
  if (dataLines.length) events.push({ event: eventName, data: dataLines.join("\n") });
  return events;
}

function safeGradioError(data) {
  try {
    const parsed = JSON.parse(data);
    return typeof parsed === "string" ? parsed : (parsed?.message || parsed?.error || "Gradio inference failed.");
  } catch {
    return data.slice(0, 500) || "Gradio inference failed.";
  }
}

export function normalizeProbabilities(value) {
  let source = value;
  if (source && typeof source === "object" && Array.isArray(source.confidences)) {
    source = Object.fromEntries(
      source.confidences
        .filter((item) => item && typeof item.label === "string")
        .map((item) => [item.label, Number(item.confidence)])
    );
  }
  if (!source || typeof source !== "object" || Array.isArray(source)) {
    throw Object.assign(new Error("Inference returned no class probabilities."), {
      statusCode: 502,
      code: "INVALID_PROBABILITIES",
    });
  }
  const entries = Object.entries(source);
  if (!entries.length || entries.some(([, number]) => !Number.isFinite(Number(number)))) {
    throw Object.assign(new Error("Inference returned invalid class probabilities."), {
      statusCode: 502,
      code: "INVALID_PROBABILITIES",
    });
  }
  return Object.fromEntries(entries.map(([label, number]) => [label, Number(number)]));
}

export function normalizeConfidence(value) {
  const parsed = typeof value === "string" ? Number.parseFloat(value) : Number(value);
  if (!Number.isFinite(parsed)) {
    throw Object.assign(new Error("Inference returned an invalid confidence value."), {
      statusCode: 502,
      code: "INVALID_CONFIDENCE",
    });
  }
  const normalized = parsed > 1 ? parsed / 100 : parsed;
  if (normalized < 0 || normalized > 1) {
    throw Object.assign(new Error("Inference confidence is outside the valid range."), {
      statusCode: 502,
      code: "INVALID_CONFIDENCE",
    });
  }
  return normalized;
}

export async function gradioImageToBase64(value) {
  if (typeof value === "string" && value.length) {
    return value.startsWith("data:") ? value.split(",", 2)[1] : value;
  }
  const imageUrl = value?.url;
  if (typeof imageUrl !== "string" || !imageUrl) {
    throw Object.assign(new Error("Grad-CAM image was missing from the inference response."), {
      statusCode: 502,
      code: "MISSING_GRADCAM_IMAGE",
    });
  }

  const parsedUrl = new URL(imageUrl, SPACE_URL);
  if (parsedUrl.protocol !== "https:" || parsedUrl.hostname !== new URL(SPACE_URL).hostname ||
      (parsedUrl.port && parsedUrl.port !== "443") || parsedUrl.username || parsedUrl.password) {
    throw Object.assign(new Error("Rejected an unexpected image URL from the inference service."), {
      statusCode: 502,
      code: "INVALID_GRADCAM_URL",
    });
  }

  const response = await fetch(parsedUrl, {
    headers: process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {},
    redirect: "error",
    signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) {
    throw Object.assign(new Error(`Could not retrieve Grad-CAM image (${response.status}).`), {
      statusCode: 502,
      code: "GRADCAM_DOWNLOAD_FAILED",
    });
  }
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.startsWith("image/")) {
    throw Object.assign(new Error("Inference service returned a non-image Grad-CAM file."), {
      statusCode: 502,
      code: "INVALID_GRADCAM_CONTENT_TYPE",
    });
  }
  const bytes = Buffer.from(await response.arrayBuffer());
  if (!bytes.length || bytes.length > 5 * 1024 * 1024) {
    throw Object.assign(new Error("Grad-CAM image is empty or exceeds the 5 MB limit."), {
      statusCode: 502,
      code: "INVALID_GRADCAM_SIZE",
    });
  }
  return bytes.toString("base64");
}

export function handleError(res, error) {
  const status = Number.isInteger(error?.statusCode) ? error.statusCode : 502;
  console.error("[NeuroScan API]", error?.code || "UPSTREAM_ERROR", error?.message || error);
  return jsonError(res, status, error?.message || "Inference service request failed.", error?.code);
}

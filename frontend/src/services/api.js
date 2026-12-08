/**
 * NeuroScan AI - API Service
 * Handles communication with the FastAPI backend.
 *
 * SECURITY NOTICE:
 * Client-side environment variables prefixed with VITE_ (such as VITE_NEUROSCAN_API_KEY)
 * are bundled directly into client-side JavaScript assets during Vite build time.
 * Anyone inspecting browser dev tools or network traffic can extract this key.
 * In production deployments, client authentication must be handled via secure backend sessions,
 * OAuth2/OIDC proxy, or server-side API gateways rather than embedding shared secrets in client bundles.
 */

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const NEUROSCAN_API_KEY = import.meta.env.VITE_NEUROSCAN_API_KEY || '';

/**
 * Construct request headers with X-API-Key when configured.
 * @returns {Record<string, string>}
 */
function getAuthHeaders() {
  const headers = {};
  if (NEUROSCAN_API_KEY) {
    headers['X-API-Key'] = NEUROSCAN_API_KEY;
  }
  return headers;
}

/**
 * Check backend health and model loading status (Public endpoint).
 * @returns {Promise<Object>} Health response
 */
export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (!res.ok) {
      throw new Error(`Health check failed with status: ${res.status}`);
    }
    return await res.json();
  } catch (error) {
    console.error('API Error (checkHealth):', error);
    throw error;
  }
}

/**
 * Submit an MRI scan for tumor classification prediction (Protected endpoint).
 * @param {File} file - Image file (PNG, JPG, JPEG)
 * @returns {Promise<Object>} Prediction response
 */
export async function predictImage(file) {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch(`${API_BASE_URL}/predict`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      const errorMsg = data.detail || `Prediction failed with status: ${res.status}`;
      throw new Error(errorMsg);
    }

    return data;
  } catch (error) {
    console.error('API Error (predictImage):', error);
    throw error;
  }
}

/**
 * Submit an MRI scan for prediction AND Grad-CAM visual explainability (Protected endpoint).
 * @param {File} file - Image file (PNG, JPG, JPEG)
 * @param {number|null} targetClass - Optional class index (0, 1, 2)
 * @returns {Promise<Object>} Explain response with base64 images
 */
export async function explainImage(file, targetClass = null) {
  const formData = new FormData();
  formData.append('file', file);

  const url = new URL(`${API_BASE_URL}/explain`);
  if (targetClass !== null && targetClass !== undefined) {
    url.searchParams.append('target_class', targetClass);
  }

  try {
    const res = await fetch(url.toString(), {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    });

    const data = await res.json();

    if (!res.ok) {
      const errorMsg = data.detail || `Explainability generation failed with status: ${res.status}`;
      throw new Error(errorMsg);
    }

    return data;
  } catch (error) {
    console.error('API Error (explainImage):', error);
    throw error;
  }
}

export default {
  checkHealth,
  predictImage,
  explainImage,
};

# NeuroScan AI Vercel integration patch

This is a **separate working copy** of the Vercel integration files. It does not modify the original project.

## Files

- `api/health.js`, `api/predict.js`, `api/explain.js`
- `api/_gradio.js` shared Gradio upload, SSE, validation, and image handling
- `src/services/api.js` browser API client replacement for the existing frontend service
- `vite.config.js` removes the local FastAPI development proxy
- `package.json` adds the server-side `busboy` dependency

## Important deployment configuration

1. Set Vercel Root Directory to `frontend`.
2. Set `HF_TOKEN` in Vercel Environment Variables for Production and Preview (and Development if needed).
3. Do not use `VITE_HF_TOKEN`. Never expose the Hugging Face token in browser variables.
4. Keep the Hugging Face Space and model repo as currently deployed.

## API contract derived from the supplied Space `app.py`

- `/predict` wrapper returns six Gradio outputs; this API returns the three classification values needed by the frontend.
- `/explain` wrapper returns eight Gradio outputs; this API maps them to the existing React `GradCAMViewer` and `PredictionCard` response fields.
- Health reports endpoint metadata only. It deliberately does not claim that the model is loaded or that CUDA is active.

## Important limitations

- The supplied Space source is used to map the outputs. This patch has not yet been tested against a live authenticated ZeroGPU inference request.
- Vercel function duration limits depend on the account plan and project configuration. ZeroGPU cold starts may exceed some limits. Check the deployed function's maximum duration before production use.
- `package-lock.json` must be regenerated with `npm install` in `frontend` after copying the new `package.json`.
- This serverless implementation uses Node.js built-in `fetch`, `FormData`, `Blob`, and `AbortSignal.timeout`; use a modern Node.js runtime (Node 20 or newer).

import React, { useRef, useState } from 'react';
import { UploadCloud, FileImage, X, AlertCircle, Eye, Sparkles } from 'lucide-react';

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

export default function FileUpload({ onFileSelected, selectedFile, previewUrl, onClear, isAnalyzing }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const validateAndPassFile = (file) => {
    setError(null);
    if (!file) return;

    const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
      setError('Unsupported file type. Please upload a brain MRI in PNG or JPEG format.');
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setError(`File size exceeds 10 MB limit (${(file.size / (1024 * 1024)).toFixed(1)} MB).`);
      return;
    }

    onFileSelected(file);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      validateAndPassFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      validateAndPassFile(e.target.files[0]);
    }
  };

  // Helper to load a demo sample scan directly in browser
  const handleLoadDemoSample = async (type) => {
    try {
      // Create a clean demo synthetic canvas or fetch sample
      const canvas = document.createElement('canvas');
      canvas.width = 224;
      canvas.height = 224;
      const ctx = canvas.getContext('2d');

      // Draw synthetic brain-like scan
      ctx.fillStyle = '#05070d';
      ctx.fillRect(0, 0, 224, 224);

      // Skull boundary
      ctx.beginPath();
      ctx.ellipse(112, 112, 85, 95, 0, 0, Math.PI * 2);
      ctx.fillStyle = '#1e293b';
      ctx.fill();
      ctx.strokeStyle = '#475569';
      ctx.lineWidth = 4;
      ctx.stroke();

      // Brain parenchyma
      ctx.beginPath();
      ctx.ellipse(112, 112, 75, 85, 0, 0, Math.PI * 2);
      ctx.fillStyle = '#334155';
      ctx.fill();

      // Ventricles
      ctx.beginPath();
      ctx.ellipse(98, 112, 12, 30, -0.2, 0, Math.PI * 2);
      ctx.ellipse(126, 112, 12, 30, 0.2, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();

      // Simulated Tumor lesion
      ctx.beginPath();
      if (type === 'meningioma') {
        // Dural tail near skull boundary
        ctx.arc(60, 90, 22, 0, Math.PI * 2);
      } else if (type === 'glioma') {
        // Infiltrative parenchymal mass
        ctx.arc(145, 130, 26, 0, Math.PI * 2);
      } else {
        // Sellar/suprasellar pituitary mass
        ctx.arc(112, 145, 18, 0, Math.PI * 2);
      }
      ctx.fillStyle = '#f8fafc';
      ctx.shadowColor = '#ffffff';
      ctx.shadowBlur = 10;
      ctx.fill();

      canvas.toBlob((blob) => {
        const file = new File([blob], `synthetic_demo_${type}_scan.png`, { type: 'image/png' });
        validateAndPassFile(file);
      }, 'image/png');
    } catch (err) {
      console.error('Failed to generate demo scan:', err);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <FileImage className="w-5 h-5 text-cyan-400" />
            <span>Upload Brain MRI Scan</span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">Supports single-slice axial, coronal, or sagittal T1-weighted contrast scans</p>
        </div>

        {selectedFile && (
          <button
            onClick={onClear}
            disabled={isAnalyzing}
            className="flex items-center space-x-1 text-xs text-slate-400 hover:text-rose-400 transition-colors p-1.5 rounded-lg hover:bg-slate-800"
          >
            <X className="w-4 h-4" />
            <span>Clear</span>
          </button>
        )}
      </div>

      {/* MRI-only upload warning */}
      <div className="mb-4 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="text-sm font-semibold text-amber-300">MRI Images Only</p>
            <p className="text-xs text-amber-100/80 leading-relaxed">
              Upload only brain MRI scans in PNG or JPEG format. This application does not verify whether an uploaded image is a genuine MRI. Non-MRI images may produce inaccurate or misleading predictions.
            </p>
            <p className="text-xs text-amber-200/70 leading-relaxed">
              Research and educational prototype only. Not intended for medical diagnosis or treatment decisions.
            </p>
          </div>
        </div>
      </div>

      {/* Drag & Drop Area */}
      {!selectedFile ? (
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center cursor-pointer transition-all ${
            isDragOver
              ? 'border-cyan-400 bg-cyan-950/20'
              : 'border-slate-700/80 hover:border-slate-600 bg-slate-950/50 hover:bg-slate-950/80'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,image/png,image/jpeg"
            onChange={handleFileChange}
            className="hidden"
          />

          <div className="w-14 h-14 rounded-full bg-slate-800 flex items-center justify-center text-cyan-400 mb-3 border border-slate-700">
            <UploadCloud className="w-7 h-7" />
          </div>

          <p className="text-sm font-medium text-slate-200">
            Drag & drop your MRI scan here, or <span className="text-cyan-400 hover:underline">browse</span>
          </p>
          <p className="text-xs text-slate-500 mt-1">PNG or JPEG up to 10 MB</p>

          {/* Quick Demo Previews */}
          <div className="mt-6 pt-5 border-t border-slate-800 w-full text-center">
            <p className="text-xs text-slate-400 mb-2 flex items-center justify-center gap-1 font-medium">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              <span>Don't have a scan on hand? Try a demo slice:</span>
            </p>
            <div className="flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); handleLoadDemoSample('glioma'); }}
                className="text-xs px-2.5 py-1 rounded-md bg-slate-800 hover:bg-cyan-900/40 text-slate-300 hover:text-cyan-200 border border-slate-700 transition-colors"
              >
                Simulated Glioma
              </button>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); handleLoadDemoSample('meningioma'); }}
                className="text-xs px-2.5 py-1 rounded-md bg-slate-800 hover:bg-cyan-900/40 text-slate-300 hover:text-cyan-200 border border-slate-700 transition-colors"
              >
                Simulated Meningioma
              </button>
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); handleLoadDemoSample('pituitary'); }}
                className="text-xs px-2.5 py-1 rounded-md bg-slate-800 hover:bg-cyan-900/40 text-slate-300 hover:text-cyan-200 border border-slate-700 transition-colors"
              >
                Simulated Pituitary
              </button>
            </div>
          </div>
        </div>
      ) : (
        /* Preview Selected File */
        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-4 flex flex-col sm:flex-row items-center gap-4">
          <div className="relative w-36 h-36 rounded-lg overflow-hidden border border-slate-700 bg-black flex-shrink-0">
            <img
              src={previewUrl}
              alt="Uploaded MRI Preview"
              className="w-full h-full object-contain"
            />
            <div className="absolute bottom-1 right-1 bg-black/70 px-1.5 py-0.5 rounded text-[10px] text-slate-300 flex items-center gap-1">
              <Eye className="w-3 h-3 text-cyan-400" />
              <span>Preview</span>
            </div>
          </div>

          <div className="flex-1 text-center sm:text-left space-y-2">
            <div>
              <div className="flex items-center gap-2 flex-wrap justify-center sm:justify-start">
                <p className="text-sm font-semibold text-white truncate max-w-xs">{selectedFile.name}</p>
                {selectedFile.name.startsWith('synthetic_demo') && (
                  <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/30">
                    Synthetic Demo
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-400">
                {(selectedFile.size / 1024).toFixed(1)} KB &bull; {selectedFile.type || 'image/png'}
              </p>
            </div>

            <div className="flex items-center justify-center sm:justify-start gap-2 pt-1">
              <button
                onClick={() => fileInputRef.current?.click()}
                disabled={isAnalyzing}
                className="text-xs px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors"
              >
                Choose Different File
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".png,.jpg,.jpeg,image/png,image/jpeg"
                onChange={handleFileChange}
                className="hidden"
              />
            </div>
          </div>
        </div>
      )}

      {/* Error Message */}
      {error && (
        <div className="mt-3 flex items-center space-x-2 text-rose-400 bg-rose-500/10 border border-rose-500/20 px-3 py-2 rounded-lg text-xs">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}

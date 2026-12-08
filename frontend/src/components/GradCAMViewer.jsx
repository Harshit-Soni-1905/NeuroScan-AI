import React, { useState } from 'react';
import { Eye, Layers, Flame, Download, Info, Sparkles, Sliders } from 'lucide-react';

export default function GradCAMViewer({ explainResult, originalPreviewUrl }) {
  const [viewMode, setViewMode] = useState('side-by-side'); // 'side-by-side' | 'overlay' | 'heatmap'

  if (!explainResult) return null;

  const { heatmap_base64, overlay_base64, target_class_explained, disclaimer } = explainResult;
  const heatmapSrc = `data:image/png;base64,${heatmap_base64}`;
  const overlaySrc = `data:image/png;base64,${overlay_base64}`;

  const downloadImage = (base64Data, filename) => {
    const link = document.createElement('a');
    link.href = `data:image/png;base64,${base64Data}`;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-6">

      {/* Header & Controls */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center space-x-2">
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-cyan-400" />
              <span>Grad-CAM Visual Explainability (XAI)</span>
            </h3>
            <span className="text-xs px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-300 border border-cyan-500/20 font-medium">
              Target: {target_class_explained}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            Class activation map computed from gradients of final residual block (layer4[-1])
          </p>
        </div>

        {/* View Mode Toggle */}
        <div className="flex items-center bg-slate-950 p-1 rounded-xl border border-slate-800 self-stretch sm:self-auto justify-center">
          <button
            onClick={() => setViewMode('side-by-side')}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
              viewMode === 'side-by-side'
                ? 'bg-cyan-500 text-white shadow-md'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Triptych View</span>
          </button>

          <button
            onClick={() => setViewMode('overlay')}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
              viewMode === 'overlay'
                ? 'bg-cyan-500 text-white shadow-md'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Overlay Focus</span>
          </button>

          <button
            onClick={() => setViewMode('heatmap')}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
              viewMode === 'heatmap'
                ? 'bg-cyan-500 text-white shadow-md'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Flame className="w-3.5 h-3.5" />
            <span>Heatmap Only</span>
          </button>
        </div>
      </div>

      {/* Main Display Area */}
      {viewMode === 'side-by-side' ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">

          {/* 1. Original MRI */}
          <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col items-center">
            <div className="w-full aspect-square bg-black rounded-lg overflow-hidden border border-slate-800 flex items-center justify-center relative group">
              <img
                src={originalPreviewUrl}
                alt="Original MRI"
                className="w-full h-full object-contain"
              />
              <div className="absolute top-2 left-2 bg-black/70 backdrop-blur-sm px-2 py-0.5 rounded text-[11px] font-medium text-slate-300">
                1. Input MRI Scan
              </div>
            </div>
            <p className="text-xs text-slate-400 mt-2 font-medium">Original Grayscale T1</p>
          </div>

          {/* 2. Grad-CAM Heatmap */}
          <div className="bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 flex flex-col items-center">
            <div className="w-full aspect-square bg-black rounded-lg overflow-hidden border border-slate-800 flex items-center justify-center relative group">
              <img
                src={heatmapSrc}
                alt="Grad-CAM JET Heatmap"
                className="w-full h-full object-contain"
              />
              <div className="absolute top-2 left-2 bg-black/70 backdrop-blur-sm px-2 py-0.5 rounded text-[11px] font-medium text-cyan-300">
                2. Activation Heatmap
              </div>
              <button
                onClick={() => downloadImage(heatmap_base64, `gradcam_heatmap_${target_class_explained}.png`)}
                className="absolute bottom-2 right-2 p-1.5 rounded-md bg-black/70 hover:bg-slate-800 text-slate-300 hover:text-white transition-opacity opacity-0 group-hover:opacity-100"
                title="Download Heatmap"
              >
                <Download className="w-3.5 h-3.5" />
              </button>
            </div>
            <p className="text-xs text-slate-400 mt-2 font-medium">ColorMap JET (0.0 to 1.0)</p>
          </div>

          {/* 3. Blended Overlay */}
          <div className="bg-slate-950/70 border border-cyan-500/30 rounded-xl p-3 flex flex-col items-center shadow-lg shadow-cyan-950/30">
            <div className="w-full aspect-square bg-black rounded-lg overflow-hidden border border-cyan-500/40 flex items-center justify-center relative group">
              <img
                src={overlaySrc}
                alt="Blended Overlay"
                className="w-full h-full object-contain"
              />
              <div className="absolute top-2 left-2 bg-cyan-950/80 border border-cyan-500/30 backdrop-blur-sm px-2 py-0.5 rounded text-[11px] font-semibold text-cyan-300">
                3. Blended Overlay (α=0.4)
              </div>
              <button
                onClick={() => downloadImage(overlay_base64, `gradcam_overlay_${target_class_explained}.png`)}
                className="absolute bottom-2 right-2 p-1.5 rounded-md bg-black/70 hover:bg-slate-800 text-slate-300 hover:text-white transition-opacity opacity-0 group-hover:opacity-100"
                title="Download Overlay"
              >
                <Download className="w-3.5 h-3.5" />
              </button>
            </div>
            <p className="text-xs text-cyan-300 mt-2 font-medium">Attention Localization Overlay</p>
          </div>

        </div>
      ) : viewMode === 'overlay' ? (
        /* Focus View for Overlay */
        <div className="flex flex-col items-center justify-center bg-slate-950/80 border border-cyan-500/30 rounded-xl p-6">
          <div className="max-w-md w-full aspect-square bg-black rounded-xl overflow-hidden border border-cyan-500/40 relative shadow-2xl">
            <img
              src={overlaySrc}
              alt="Overlay Focus"
              className="w-full h-full object-contain"
            />
            <div className="absolute top-3 left-3 bg-black/80 px-2.5 py-1 rounded-lg text-xs font-semibold text-cyan-300 border border-slate-700">
              Blended Overlay (α=0.4) &bull; Class: {target_class_explained}
            </div>
          </div>
          <div className="mt-4 flex items-center gap-3">
            <button
              onClick={() => downloadImage(overlay_base64, `neuroscan_overlay_${target_class_explained}.png`)}
              className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold shadow-md transition-colors"
            >
              <Download className="w-4 h-4" />
              <span>Download High-Res Overlay</span>
            </button>
          </div>
        </div>
      ) : (
        /* Focus View for Heatmap */
        <div className="flex flex-col items-center justify-center bg-slate-950/80 border border-slate-800 rounded-xl p-6">
          <div className="max-w-md w-full aspect-square bg-black rounded-xl overflow-hidden border border-slate-700 relative shadow-2xl">
            <img
              src={heatmapSrc}
              alt="Heatmap Focus"
              className="w-full h-full object-contain"
            />
            <div className="absolute top-3 left-3 bg-black/80 px-2.5 py-1 rounded-lg text-xs font-semibold text-cyan-300 border border-slate-700">
              Grad-CAM JET Heatmap &bull; Class: {target_class_explained}
            </div>
          </div>
          <div className="mt-4 flex items-center gap-3">
            <button
              onClick={() => downloadImage(heatmap_base64, `neuroscan_heatmap_${target_class_explained}.png`)}
              className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold border border-slate-700 shadow-md transition-colors"
            >
              <Download className="w-4 h-4" />
              <span>Download JET Heatmap</span>
            </button>
          </div>
        </div>
      )}

      {/* Explanatory Technical Callout */}
      <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-4 text-xs text-slate-400 space-y-2">
        <div className="flex items-center gap-1.5 text-slate-300 font-semibold">
          <Info className="w-4 h-4 text-cyan-400" />
          <span>How Grad-CAM Computes This Visualization</span>
        </div>
        <p className="leading-relaxed">
          The gradients of the target class score (y<sup>c</sup>) with respect to feature activation maps (A<sup>k</sup>) in the final residual block (<code className="text-cyan-300 font-mono">model.layer4[-1]</code>) are globally pooled to calculate neuron importance weights &alpha;<sub>k</sub><sup>c</sup> = (1/Z) &sum;<sub>i,j</sub> [&part;y<sup>c</sup> / &part;A<sub>i,j</sub><sup>k</sup>]. The resulting weighted combination is passed through a ReLU nonlinearity to highlight features with a positive influence on the prediction:
        </p>
        <div className="p-2 rounded bg-slate-900 border border-slate-800 font-mono text-[11px] text-cyan-300 text-center">
          L_GradCAM^c = ReLU( ∑_k α_k^c · A^k )
        </div>
        <p className="text-[11px] text-slate-500 italic">
          High-intensity red/yellow regions mark areas strongly activating the convolutional filters for <strong>{target_class_explained}</strong>.
        </p>
      </div>

    </div>
  );
}

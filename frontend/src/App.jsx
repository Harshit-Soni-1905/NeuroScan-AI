import React, { useState } from 'react';
import Navbar from './components/Navbar';
import FileUpload from './components/FileUpload';
import PredictionCard from './components/PredictionCard';
import GradCAMViewer from './components/GradCAMViewer';
import { explainImage } from './services/api';
import { Sparkles, RefreshCw, AlertCircle, FileSearch, ShieldCheck } from 'lucide-react';

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState('');
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleFileSelected = (file) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setError(null);
    setResult(null);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const handleRunAnalysis = async () => {
    if (!selectedFile) return;

    setIsAnalyzing(true);
    setError(null);
    setAnalysisStep('Uploading scan and preparing inference...');

    try {
      setAnalysisStep('Running ResNet50 classification and generating Grad-CAM...');
      const startTime = performance.now();
      const data = await explainImage(selectedFile);
      const clientDuration = performance.now() - startTime;

      setResult({
        prediction: {
          predicted_class: data.predicted_class,
          predicted_class_index: data.predicted_class_index,
          confidence: data.confidence,
          probabilities: data.probabilities,
          model_name: data.model_name,
        },
        explain: data,
        inferenceTimeMs: clientDuration,
      });
    } catch (err) {
      console.error('Inference error:', err);
      setError(err.message || 'An error occurred during model inference and Grad-CAM generation.');
    } finally {
      setIsAnalyzing(false);
      setAnalysisStep('');
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-8 items-start">
          <div className="lg:col-span-5 space-y-5">
            <FileUpload
              onFileSelected={handleFileSelected}
              selectedFile={selectedFile}
              previewUrl={previewUrl}
              onClear={handleClear}
              isAnalyzing={isAnalyzing}
            />

            {selectedFile && (
              <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-4">
                <button
                  onClick={handleRunAnalysis}
                  disabled={isAnalyzing}
                  className={`w-full py-3.5 px-6 rounded-xl font-bold text-sm flex items-center justify-center space-x-2 transition-all shadow-lg ${
                    isAnalyzing
                      ? 'bg-slate-800 text-slate-400 cursor-not-allowed border border-slate-700'
                      : 'bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white shadow-cyan-500/25 hover:shadow-cyan-500/40 transform hover:-translate-y-0.5'
                  }`}
                >
                  {isAnalyzing ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin text-cyan-400" />
                      <span>{analysisStep || 'Analyzing MRI Scan...'}</span>
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-4 h-4 text-cyan-200" />
                      <span>Classify & Generate Grad-CAM</span>
                    </>
                  )}
                </button>

                <p className="text-[11px] text-slate-400 text-center flex items-center justify-center gap-1.5">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Stateless execution &bull; Scan processed in-memory (zero persistent storage)</span>
                </p>
              </div>
            )}

            {error && (
              <div className="bg-rose-500/10 border border-rose-500/30 rounded-2xl p-4 text-rose-300 text-xs flex items-start space-x-3">
                <AlertCircle className="w-5 h-5 text-rose-400 flex-shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold text-rose-200">Analysis Error</p>
                  <p>{error}</p>
                </div>
              </div>
            )}

            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 text-xs text-slate-400 space-y-2.5">
              <span className="font-semibold text-slate-300 uppercase tracking-wider text-[11px] block">
                Deep Learning Model Specification
              </span>
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div className="bg-slate-950/60 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block">Architecture</span>
                  <span className="text-white font-medium">ResNet50 Transfer Learning</span>
                </div>
                <div className="bg-slate-950/60 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block">Dataset</span>
                  <span className="text-white font-medium">Cheng Figshare (3,064 scans)</span>
                </div>
                <div className="bg-slate-950/60 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block">Validation Macro F1</span>
                  <span className="text-emerald-400 font-mono font-bold">0.9630 (Epoch 14)</span>
                </div>
                <div className="bg-slate-950/60 p-2.5 rounded-lg border border-slate-800">
                  <span className="text-slate-500 block">Patient Split Isolation</span>
                  <span className="text-cyan-400 font-mono font-bold">Zero Leakage Split</span>
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 space-y-5">
            {!result ? (
              <div className="bg-slate-900/40 border border-slate-800/80 rounded-2xl p-12 text-center flex flex-col items-center justify-center min-h-[460px]">
                <div className="w-16 h-16 rounded-2xl bg-slate-800/60 border border-slate-700/60 flex items-center justify-center text-slate-500 mb-4">
                  <FileSearch className="w-8 h-8 text-slate-400" />
                </div>
                <h3 className="text-lg font-semibold text-white">No Scan Analyzed Yet</h3>
                <p className="text-xs text-slate-400 max-w-sm mt-1.5 leading-relaxed">
                  Upload an axial, coronal, or sagittal brain MRI slice on the left, then click <strong>Classify & Generate Grad-CAM</strong> to view the model prediction, class probabilities, and activation visualization.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <PredictionCard
                  prediction={result.prediction}
                  inferenceTimeMs={result.inferenceTimeMs}
                />
                <GradCAMViewer
                  explainResult={result.explain}
                  originalPreviewUrl={previewUrl}
                />
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="border-t border-slate-900 bg-slate-950/80 text-xs text-slate-500 py-5 mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-3">
          <p>
            &copy; {new Date().getFullYear()} <strong>NeuroScan AI</strong> &bull; Senior Engineering Project
          </p>
          <div className="flex items-center space-x-3 text-[11px]">
            <span>PyTorch</span>
            <span>&bull;</span>
            <span>React 18</span>
            <span>&bull;</span>
            <span>Tailwind CSS</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

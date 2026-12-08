import React from 'react';
import { Target, Clock, Award, HelpCircle, Check, Info } from 'lucide-react';

const CLASS_COLORS = {
  Meningioma: {
    bg: 'bg-indigo-500/10',
    border: 'border-indigo-500/30',
    text: 'text-indigo-400',
    bar: 'bg-indigo-500',
    badge: 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30',
  },
  Glioma: {
    bg: 'bg-rose-500/10',
    border: 'border-rose-500/30',
    text: 'text-rose-400',
    bar: 'bg-rose-500',
    badge: 'bg-rose-500/20 text-rose-300 border-rose-500/30',
  },
  Pituitary: {
    bg: 'bg-cyan-500/10',
    border: 'border-cyan-500/30',
    text: 'text-cyan-400',
    bar: 'bg-cyan-500',
    badge: 'bg-cyan-500/20 text-cyan-300 border-cyan-500/30',
  },
};

const CLASS_DESCRIPTIONS = {
  Meningioma: 'Slow-growing primary tumor arising from the arachnoid cells of the meninges surrounding brain and spinal cord.',
  Glioma: 'Intracranial neoplasm originating from glial supportive parenchymal tissue (astrocytoma, oligodendroglioma, or glioblastoma).',
  Pituitary: 'Benign adenoma developing within the sella turcica, originating from the pituitary glandular epithelium.',
};

export default function PredictionCard({ prediction, inferenceTimeMs }) {
  if (!prediction) return null;

  const { predicted_class, confidence, probabilities } = prediction;
  const primaryStyle = CLASS_COLORS[predicted_class] || CLASS_COLORS.Glioma;
  const confidencePercent = (confidence * 100).toFixed(1);

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl space-y-6">

      {/* Header & Primary Result */}
      <div>
        <div className="flex items-center justify-between text-xs text-slate-400 mb-2">
          <span className="uppercase tracking-wider font-semibold flex items-center gap-1.5">
            <Target className="w-4 h-4 text-cyan-400" />
            Model Classification Result
          </span>
          {inferenceTimeMs && (
            <span className="flex items-center gap-1 font-mono text-slate-400 bg-slate-800 px-2 py-0.5 rounded border border-slate-700">
              <Clock className="w-3 h-3 text-cyan-400" />
              {inferenceTimeMs.toFixed(1)} ms
            </span>
          )}
        </div>

        <div className={`p-4 rounded-xl border ${primaryStyle.bg} ${primaryStyle.border} flex flex-col sm:flex-row items-center justify-between gap-4`}>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Predicted Tumor Class:</span>
              <span className={`px-2.5 py-0.5 rounded-full text-xs font-bold border ${primaryStyle.badge}`}>
                Class {prediction.predicted_class_index}
              </span>
            </div>
            <h3 className={`text-2xl sm:text-3xl font-extrabold tracking-tight mt-1 ${primaryStyle.text}`}>
              {predicted_class}
            </h3>
            <p className="text-xs text-slate-300/80 mt-1.5 leading-relaxed max-w-md">
              {CLASS_DESCRIPTIONS[predicted_class]}
            </p>
          </div>

          <div className="flex flex-col items-center justify-center bg-slate-950/60 p-4 rounded-xl border border-slate-800 min-w-[120px]">
            <span className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">Confidence</span>
            <span className="text-3xl font-black text-white mt-0.5 font-mono">
              {confidencePercent}%
            </span>
            <div className="w-full bg-slate-800 h-1.5 rounded-full mt-2 overflow-hidden">
              <div
                className={`h-full ${primaryStyle.bar} transition-all duration-700 rounded-full`}
                style={{ width: `${confidencePercent}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Probability Distribution */}
      <div>
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
          <Award className="w-4 h-4 text-cyan-400" />
          <span>Softmax Probability Distribution</span>
        </h4>

        <div className="space-y-3">
          {Object.entries(probabilities || {}).map(([className, prob]) => {
            const probPct = (prob * 100).toFixed(2);
            const isHighest = className === predicted_class;
            const style = CLASS_COLORS[className] || CLASS_COLORS.Glioma;

            return (
              <div
                key={className}
                className={`p-3 rounded-xl border transition-all ${
                  isHighest
                    ? 'bg-slate-800/80 border-slate-700 shadow-md'
                    : 'bg-slate-950/40 border-slate-800/80 opacity-80'
                }`}
              >
                <div className="flex justify-between items-center text-sm mb-1.5">
                  <div className="flex items-center gap-2">
                    <span className={`font-semibold ${isHighest ? style.text : 'text-slate-300'}`}>
                      {className}
                    </span>
                    {isHighest && (
                      <span className="flex items-center gap-0.5 text-[10px] font-bold px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                        <Check className="w-2.5 h-2.5" /> Selected
                      </span>
                    )}
                  </div>
                  <span className="font-mono text-xs font-medium text-slate-200">
                    {probPct}% ({prob.toFixed(4)})
                  </span>
                </div>

                <div className="w-full bg-slate-800/80 h-2 rounded-full overflow-hidden">
                  <div
                    className={`h-full ${style.bar} transition-all duration-700 rounded-full`}
                    style={{ width: `${probPct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Model Metadata footer */}
      <div className="text-[11px] text-slate-500 pt-3 border-t border-slate-800/80 flex items-center justify-between">
        <span>Model: <strong>ResNet50BrainTumor</strong> (3-class Head)</span>
        <span>Target Conv Layer: <strong>layer4[-1]</strong></span>
      </div>

    </div>
  );
}

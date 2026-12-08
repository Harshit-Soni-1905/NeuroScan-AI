import React from 'react';
import { AlertTriangle, Info, BookOpen } from 'lucide-react';

export default function DisclaimerBanner() {
  return (
    <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 mb-6 shadow-sm">
      <div className="flex items-start space-x-3">
        <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="text-xs sm:text-sm text-amber-200/90 leading-relaxed space-y-1">
          <p className="font-semibold text-amber-300 flex items-center gap-1.5">
            <span>Research & Educational Prototype Only</span>
            <span className="text-xs px-2 py-0.2 font-normal rounded bg-amber-400/20 text-amber-200">Non-Clinical</span>
          </p>
          <p>
            NeuroScan AI is developed strictly for academic demonstration and machine learning explainability research. It is <strong>not</strong> certified by the FDA or CE for clinical diagnosis, patient management, or treatment decisions.
          </p>
          <p className="text-xs text-amber-300/70">
            Grad-CAM visual localization illustrates convolutional gradient activation correlation, representing model focus regions rather than definitive anatomical tumor boundaries.
          </p>
        </div>
      </div>
    </div>
  );
}

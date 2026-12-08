import React, { useState, useEffect } from 'react';
import { Activity, Cpu, ShieldAlert, CheckCircle2, AlertCircle, RefreshCw } from 'lucide-react';
import { checkHealth } from '../services/api';

export default function Navbar() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  const fetchHealthStatus = async () => {
    setLoading(true);
    try {
      const data = await checkHealth();
      setHealth(data);
      setError(false);
    } catch (err) {
      setError(true);
      setHealth(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHealthStatus();
    const interval = setInterval(fetchHealthStatus, 30000); // Check every 30s
    return () => clearInterval(interval);
  }, []);

  return (
    <header className="sticky top-0 z-50 bg-slate-900/90 backdrop-blur-md border-b border-slate-800 shadow-lg">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">

        {/* Logo and Title */}
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
            <Activity className="w-6 h-6 text-white animate-pulse" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-bold text-lg tracking-tight text-white">NeuroScan AI</span>
              <span className="text-xs px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 font-medium border border-cyan-500/20">
                ResNet50 + Grad-CAM
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">Brain Tumor Classification & Explainable AI Diagnostic Support</p>
          </div>
        </div>

        {/* Status Badge & System Info */}
        <div className="flex items-center space-x-4">
          {loading && !health ? (
            <div className="flex items-center space-x-2 text-xs text-slate-400">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-cyan-400" />
              <span>Connecting to API...</span>
            </div>
          ) : error || !health?.model_loaded ? (
            <div className="flex items-center space-x-2 px-3 py-1.5 rounded-full bg-rose-500/10 border border-rose-500/30 text-rose-400 text-xs font-medium">
              <AlertCircle className="w-4 h-4" />
              <span className="hidden md:inline">Backend Offline or Model Not Loaded</span>
              <span className="md:hidden">Offline</span>
            </div>
          ) : (
            <div className="flex items-center space-x-3">
              <div className="hidden lg:flex items-center space-x-3 text-xs text-slate-300 bg-slate-800/80 px-3 py-1.5 rounded-lg border border-slate-700/60">
                <div className="flex items-center space-x-1">
                  <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                  <span className="uppercase font-semibold text-cyan-300">{health.device}</span>
                </div>
                <span className="text-slate-600">|</span>
                <span>Epoch: <strong className="text-white">{health.checkpoint_epoch}</strong></span>
                <span className="text-slate-600">|</span>
                <span>Val F1: <strong className="text-emerald-400">{health.val_macro_f1?.toFixed(4)}</strong></span>
              </div>

              <div className="flex items-center space-x-2 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-medium">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 animate-pulse" />
                <span>System Ready</span>
              </div>
            </div>
          )}

          <button
            onClick={fetchHealthStatus}
            className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition-colors border border-slate-700"
            title="Refresh Status"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin text-cyan-400' : ''}`} />
          </button>
        </div>

      </div>
    </header>
  );
}

import React from 'react';
import { Play, Pause, ChevronLeft, ChevronRight, Info, Square } from 'lucide-react';
import { STEPS } from './LLMCanvas';

export default function UI({ step, setStep, isPlaying, setIsPlaying, onResetAnim }) {
  const currentStepInfo = STEPS[step];

  return (
    <div className="absolute inset-0 pointer-events-none flex flex-col justify-end p-4 md:p-6 pb-8">
      <div className="flex flex-col md:flex-row justify-between items-end gap-4 w-full">
        {/* Left: Step Band */}
        <div className="bg-gray-900/80 backdrop-blur-md border border-gray-700 p-4 md:p-6 rounded-xl w-full md:max-w-md pointer-events-auto shadow-2xl">
          <div className="flex items-center gap-3 mb-2">
            <div className="bg-blue-500 text-white text-xs font-bold px-2 py-1 rounded">
              STEP {step + 1}/{STEPS.length}
            </div>
            <h1 className="text-lg md:text-xl font-bold text-white">{currentStepInfo.name}</h1>
          </div>
          <p className="text-gray-300 text-xs md:text-sm leading-relaxed">
            {currentStepInfo.desc}
          </p>
        </div>

        {/* Center: Footer Controls */}
        <div className="flex justify-center pointer-events-auto shrink-0 mb-2">
          <div className="bg-gray-900/90 backdrop-blur-md border border-gray-700 p-2 rounded-full shadow-2xl flex items-center gap-2">
            <button
              onClick={() => setStep(Math.max(0, step - 1))}
              disabled={step === 0}
              className="p-3 rounded-full hover:bg-gray-800 disabled:opacity-50 disabled:hover:bg-transparent text-white transition-colors"
            >
              <ChevronLeft size={24} />
            </button>
            
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              className="p-4 rounded-full bg-blue-600 hover:bg-blue-500 text-white transition-colors shadow-lg shadow-blue-500/20"
            >
              {isPlaying ? <Pause size={24} /> : <Play size={24} />}
            </button>

            {isPlaying && step === 2 ? (
              <button
                onClick={onResetAnim}
                className="p-3 rounded-full hover:bg-gray-800 text-red-400 transition-colors"
              >
                <Square size={24} />
              </button>
            ) : (
              <button
                onClick={() => setStep(Math.min(STEPS.length - 1, step + 1))}
                disabled={step === STEPS.length - 1}
                className="p-3 rounded-full hover:bg-gray-800 disabled:opacity-50 disabled:hover:bg-transparent text-white transition-colors"
              >
                <ChevronRight size={24} />
              </button>
            )}
          </div>
        </div>

        {/* Right: Controls Info */}
        <div className="hidden md:flex bg-gray-900/80 backdrop-blur-md border border-gray-700 p-4 rounded-xl pointer-events-auto shadow-2xl flex-col gap-2 w-full md:max-w-xs">
          <h3 className="text-white font-semibold text-sm mb-1 flex items-center gap-2">
            <Info size={16} className="text-blue-400" /> Controls
          </h3>
          <div className="text-gray-400 text-xs flex items-center gap-2">
            <kbd className="bg-gray-800 px-1.5 py-0.5 rounded border border-gray-600">Left Click</kbd> Rotate
          </div>
          <div className="text-gray-400 text-xs flex items-center gap-2">
            <kbd className="bg-gray-800 px-1.5 py-0.5 rounded border border-gray-600">Right Click</kbd> Pan
          </div>
          <div className="text-gray-400 text-xs flex items-center gap-2">
            <kbd className="bg-gray-800 px-1.5 py-0.5 rounded border border-gray-600">Scroll</kbd> Zoom
          </div>
        </div>
      </div>
      
      {/* Progress Bar */}
      <div className="absolute bottom-0 left-0 right-0 h-1 bg-gray-800">
        <div 
          className="h-full bg-blue-500 transition-all duration-500 ease-in-out"
          style={{ width: `${((step + 1) / STEPS.length) * 100}%` }}
        />
      </div>
    </div>
  );
}

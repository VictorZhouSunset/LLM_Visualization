import React, { useState } from 'react';
import LLMCanvas, { STEPS } from './components/LLMCanvas';
import UI from './components/UI';

export default function App() {
  const [step, setStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [animKey, setAnimKey] = useState(0);

  const handleResetAnim = () => {
    setAnimKey(k => k + 1);
    setIsPlaying(false);
  };

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-gray-900 font-sans">
      <LLMCanvas step={step} isPlaying={isPlaying} animKey={animKey} />
      <UI step={step} setStep={setStep} isPlaying={isPlaying} setIsPlaying={setIsPlaying} onResetAnim={handleResetAnim} />
    </div>
  );
}


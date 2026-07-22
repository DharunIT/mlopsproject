import React, { useState } from 'react';

export default function PredictionPanel({ datasetInfo }) {
  const [prediction, setPrediction] = useState(null);

  const handlePredict = async () => {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ inputs: {} })
    });
    const data = await res.json();
    setPrediction(data.predictions[0]);
  };

  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>Defect Prediction Panel</h3>
      <button onClick={handlePredict} style={{ margin: '16px 0', padding: '10px 20px', background: '#38bdf8', color: '#fff', border: 'none', borderRadius: '8px', cursor: 'pointer' }}>
        Run Prediction
      </button>
      {prediction && (
        <div style={{ marginTop: '16px' }}>
          <h4>Prediction Output: {prediction.prediction === 1 ? 'DEFECT DETECTED' : 'NO DEFECT'}</h4>
          <p>Confidence: {prediction.confidence_score}%</p>
        </div>
      )}
    </div>
  );
}

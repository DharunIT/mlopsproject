import React from 'react';

export default function DatasetUpload({ setModelResults, setGraphs }) {
  const handleTrain = async () => {
    const res = await fetch('/api/train', { method: 'POST' });
    const data = await res.json();
    setModelResults(data.results);
    setGraphs(data.graphs);
  };

  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>Machine Learning Model Training</h3>
      <p style={{ color: '#94a3b8', margin: '12px 0' }}>Train Random Forest, XGBoost, and Support Vector Machines on dataset.</p>
      <button onClick={handleTrain} style={{ padding: '10px 20px', borderRadius: '8px', background: '#38bdf8', color: '#fff', border: 'none', cursor: 'pointer' }}>
        Train Models
      </button>
    </div>
  );
}

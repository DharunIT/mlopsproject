import React from 'react';

export default function ModelComparison({ results }) {
  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>Model Comparison</h3>
      <table style={{ width: '100%', marginTop: '16px', color: '#f8fafc' }}>
        <thead>
          <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1 Score</th>
          </tr>
        </thead>
        <tbody>
          {results ? results.map(r => (
            <tr key={r.model}>
              <td>{r.model}</td>
              <td>{r.accuracy}%</td>
              <td>{r.precision}%</td>
              <td>{r.recall}%</td>
              <td>{r.f1_score}%</td>
            </tr>
          )) : (
            <tr><td colSpan="5">No trained models yet.</td></tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

import React from 'react';

export default function ExperimentMatrix({ experiments, setExperiments }) {
  const handleRunExps = async () => {
    const res = await fetch('/api/experiments', { method: 'POST' });
    const data = await res.json();
    setExperiments(data.experiments);
  };

  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>5-Stage Experiment Matrix</h3>
      <button onClick={handleRunExps} style={{ margin: '16px 0', padding: '10px 20px', background: '#38bdf8', color: '#fff', border: 'none', borderRadius: '8px', cursor: 'pointer' }}>
        Run Experiments
      </button>
      <table style={{ width: '100%', color: '#f8fafc' }}>
        <thead>
          <tr>
            <th>ID</th>
            <th>Name</th>
            <th>Best Model</th>
            <th>Description</th>
          </tr>
        </thead>
        <tbody>
          {experiments.map(exp => (
            <tr key={exp.experiment_id}>
              <td>{exp.experiment_id}</td>
              <td>{exp.name}</td>
              <td>{exp.best_model}</td>
              <td>{exp.description}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

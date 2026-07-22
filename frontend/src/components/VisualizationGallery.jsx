import React from 'react';

export default function VisualizationGallery({ graphs }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '24px' }}>
      {Object.entries(graphs).map(([name, base64]) => (
        <div key={name} style={{ background: 'rgba(15,23,42,0.75)', padding: '16px', borderRadius: '16px' }}>
          <h4 style={{ textTransform: 'capitalize', color: '#38bdf8' }}>{name.replace('_', ' ')}</h4>
          <img src={`data:image/png;base64,${base64}`} alt={name} style={{ width: '100%', borderRadius: '12px', marginTop: '12px' }} />
        </div>
      ))}
    </div>
  );
}

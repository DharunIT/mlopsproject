import React from 'react';

export default function ReportDownload() {
  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>Reports & Downloads</h3>
      <div style={{ display: 'flex', gap: '16px', marginTop: '16px' }}>
        <a href="/api/reports/download/pdf" style={{ padding: '10px 20px', background: '#38bdf8', color: '#fff', borderRadius: '8px', textDecoration: 'none' }}>
          Download PDF Report
        </a>
        <a href="/api/reports/download/csv" style={{ padding: '10px 20px', background: 'rgba(255,255,255,0.1)', color: '#fff', borderRadius: '8px', textDecoration: 'none' }}>
          Download CSV Report
        </a>
      </div>
    </div>
  );
}

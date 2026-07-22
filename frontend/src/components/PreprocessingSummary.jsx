import React from 'react';

export default function PreprocessingSummary({ info }) {
  return (
    <div style={{ background: 'rgba(15,23,42,0.75)', padding: '24px', borderRadius: '16px' }}>
      <h3>Preprocessing Summary</h3>
      {info && (
        <div style={{ marginTop: '16px' }}>
          <p>Total Rows: {info.num_rows}</p>
          <p>Total Columns: {info.num_cols}</p>
          <p>Target Column: {info.target_column}</p>
          <p>Missing Values: {info.total_missing}</p>
          <p>Duplicate Records: {info.duplicate_count}</p>
        </div>
      )}
    </div>
  );
}

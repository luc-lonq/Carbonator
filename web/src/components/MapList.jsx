function settingsText(settings) {
  return Object.entries(settings)
    .map(([k, v]) => `${k} ${v === true ? "yes" : v === false ? "no" : v}`)
    .join(", ");
}

// The maps generated with m, m included, in the order they were made.
function generationOf(maps, m) {
  return maps.filter((x) => (m.generation ? x.generation === m.generation : x.id === m.id)).sort((a, b) => a.id - b.id);
}

export default function MapList({ maps, error, onPreview }) {
  return (
    <section>
      <h2 className="text-xl font-semibold mb-2">Maps</h2>
      {error && <div role="alert" className="alert alert-error">{error}</div>}
      {!error && maps.length === 0 && <p className="opacity-70">No map yet.</p>}
      {maps.length > 0 && (
        <div className="overflow-x-auto">
          <table className="table">
            <thead>
              <tr><th>Title</th><th>Artist</th><th>By</th><th>Date</th><th>Notes</th><th>Settings</th><th></th></tr>
            </thead>
            <tbody>
              {maps.map((m) => (
                <tr key={m.id}>
                  <td>{m.title}</td>
                  <td>{m.artist}</td>
                  <td>{m.username ?? "-"}</td>
                  <td>{new Date(m.created_at).toLocaleString()}</td>
                  <td>{m.notes}</td>
                  <td className="text-xs">{settingsText(m.settings)}</td>
                  <td className="flex gap-2">
                    <button className="btn btn-sm" onClick={() => onPreview(generationOf(maps, m))}>Preview</button>
                    <a className="btn btn-sm" href={`/api/maps/${m.id}/osz`}>.osz</a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// The settings chosen for a generation; the seed is shown per map.
function settingsText({ seed, ...settings }) {
  const text = Object.entries(settings)
    .map(([k, v]) => `${k} ${v === true ? "yes" : v === false ? "no" : v}`)
    .join(", ");
  return text || "auto";
}

// The maps grouped by generation, the latest first; in a generation, in the order they were made.
// Maps made before generations existed are each alone.
function generations(maps) {
  const groups = new Map();
  for (const m of maps) {
    const key = m.generation ?? `map ${m.id}`;
    groups.set(key, [...(groups.get(key) ?? []), m]);
  }
  return [...groups.values()].map((g) => g.sort((a, b) => a.id - b.id));
}

// The star rating of a map, or of the easiest to the hardest map of a generation; maps rated before the star rating have none.
export function starsText(maps) {
  const stars = maps.map((m) => m.stars).filter((s) => s != null);
  if (!stars.length) return "-";
  const [low, high] = [Math.min(...stars), Math.max(...stars)];
  return low === high ? `${low.toFixed(2)}★` : `${low.toFixed(2)}–${high.toFixed(2)}★`;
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
              <tr>
                <th>Title</th>
                <th>Artist</th>
                <th>By</th>
                <th>Date</th>
                <th>Model</th>
                <th>Settings</th>
                <th>Versions</th>
                <th>Stars</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {generations(maps).map((g) => (
                <tr key={g[0].id}>
                  <td>{g[0].title}</td>
                  <td>{g[0].artist}</td>
                  <td>{g[0].username ?? "-"}</td>
                  <td>{new Date(g[0].created_at).toLocaleString()}</td>
                  <td>{g[0].model}</td>
                  <td className="text-xs">{settingsText(g[0].settings)}</td>
                  <td>{g.length}</td>
                  <td className="whitespace-nowrap">{starsText(g)}</td>
                  <td>
                    <div className="flex gap-2 justify-end">
                      <button className="btn btn-sm" onClick={() => onPreview(g)}>Preview</button>
                      {/* the .osz of each version, in a menu: one line per version would take too much room */}
                      <details className="dropdown dropdown-end">
                        <summary className="btn btn-sm">.osz</summary>
                        <ul className="dropdown-content menu bg-base-200 rounded-box z-10 w-64 p-2 shadow">
                          {g.map((m) => (
                            <li key={m.id}>
                              <a href={`/api/maps/${m.id}/osz`}>Seed {m.settings.seed} · {m.notes} notes · {starsText([m])}</a>
                            </li>
                          ))}
                        </ul>
                      </details>
                    </div>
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

import { useEffect, useState } from "react";
import LikeButton, { Heart } from "./LikeButton.jsx";

// The settings chosen for a generation; the seed is shown per map.
function settingsText({ seed, ...settings }) {
  const text = Object.entries(settings)
    .map(([k, v]) => `${k} ${v === true ? "yes" : v === false ? "no" : v}`)
    .join(", ");
  return text || "auto";
}

// The maps of a page grouped by generation, in the order the API gives them.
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

// One page of the maps, from the API, those of user only if given; refresh changes when maps were made, which brings back the first page,
// reload when they may have changed elsewhere (liked in the viewer), which keeps the page.
export default function MapList({ title = "Maps", user, loggedIn, refresh, reload, onPreview }) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [list, setList] = useState(null); // {maps, page, pages}, null until the first answer
  const [error, setError] = useState(null);

  useEffect(() => setPage(1), [refresh]);
  useEffect(() => {
    let stale = false; // an answer to an older search or page, arriving late, is dropped
    // while typing, one request once the typing stops
    const wait = setTimeout(() => {
      fetch(`/api/maps?${new URLSearchParams({ q: query, page, ...(user != null && { user }) })}`)
        .then((r) => r.json())
        .then((l) => stale || (setList(l), setError(null)))
        .catch(() => stale || setError("cannot reach the API"));
    }, 200);
    return () => {
      stale = true;
      clearTimeout(wait);
    };
  }, [query, page, user, refresh, reload]);

  const changed = (map) => setList((l) => ({ ...l, maps: l.maps.map((m) => (m.id === map.id ? map : m)) }));

  const found = generations(list?.maps ?? []);
  return (
    <section>
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <h2 className="text-xl font-semibold">{title}</h2>
        {list && (found.length > 0 || query) && (
          <input type="search" className="input input-sm w-64" placeholder="Search a title or an artist" aria-label="Search a title or an artist"
            value={query} onChange={(e) => { setQuery(e.target.value); setPage(1); }} />
        )}
      </div>
      {error && <div role="alert" className="alert alert-error">{error}</div>}
      {!error && list && found.length === 0 && <p className="opacity-70">{query ? `No map matches "${query}".` : "No map yet."}</p>}
      {found.length > 0 && (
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
                <th>Likes</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {found.map((g) => (
                <tr key={g[0].id}>
                  <td>{g[0].title}</td>
                  <td>{g[0].artist}</td>
                  <td>
                    {g[0].user_id != null ? <a className="link link-hover" href={`#user/${g[0].user_id}`}>{g[0].username}</a> : "-"}
                  </td>
                  <td>{new Date(g[0].created_at).toLocaleString()}</td>
                  <td>{g[0].model}</td>
                  <td className="text-xs">{settingsText(g[0].settings)}</td>
                  <td>{g.length}</td>
                  <td className="whitespace-nowrap">{starsText(g)}</td>
                  {/* the likes of all the versions; each version is liked in the .osz menu */}
                  <td>
                    <span className="flex items-center gap-1 tabular-nums" title={g.some((m) => m.liked) ? "You like a version" : undefined}>
                      <Heart full={g.some((m) => m.liked)} />
                      {g.reduce((sum, m) => sum + (m.likes ?? 0), 0)}
                    </span>
                  </td>
                  <td>
                    <div className="flex gap-2 justify-end">
                      <button className="btn btn-sm" onClick={() => onPreview(g)}>Preview</button>
                      {/* the .osz of each version, in a menu: one line per version would take too much room */}
                      <details className="dropdown dropdown-end">
                        <summary className="btn btn-sm">.osz</summary>
                        <ul className="dropdown-content menu bg-base-200 rounded-box z-10 w-80 p-2 shadow">
                          {g.map((m) => (
                            <li key={m.id} className="flex-row flex-nowrap items-center">
                              <a className="grow" href={`/api/maps/${m.id}/osz`}>Seed {m.settings.seed} · {m.notes} notes · {starsText([m])}</a>
                              <LikeButton map={m} loggedIn={loggedIn} onChange={changed} className="btn-ghost" />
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
          {list.pages > 1 && (
            <div className="flex items-center justify-center gap-3 mt-3">
              <button className="btn btn-sm" disabled={list.page <= 1} onClick={() => setPage(list.page - 1)}>Previous</button>
              <span className="text-sm tabular-nums">Page {list.page} of {list.pages}</span>
              <button className="btn btn-sm" disabled={list.page >= list.pages} onClick={() => setPage(list.page + 1)}>Next</button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

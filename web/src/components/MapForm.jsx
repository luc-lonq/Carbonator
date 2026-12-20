import { useEffect, useState } from "react";
import Field from "./Field.jsx";
import Settings from "./Settings.jsx";

function errorText(body) {
  const d = body?.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join(", ");
  return "something went wrong";
}

export default function MapForm({ onCreated, onPreview }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [made, setMade] = useState([]);
  const [versions, setVersions] = useState(4);
  const [models, setModels] = useState([]);

  useEffect(() => {
    fetch("/api/maps/models").then((r) => r.json()).then(setModels).catch(() => setModels([]));
  }, []);

  async function submit(e) {
    e.preventDefault();
    const form = new FormData(e.target);
    for (const [k, v] of [...form]) if (v === "") form.delete(k);
    setBusy(true);
    setError(null);
    setMade([]);
    try {
      const r = await fetch("/api/maps", { method: "POST", body: form });
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(errorText(body));
      setMade(body);
      onCreated();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="card bg-base-200 card-body">
      <h2 className="card-title">New map</h2>
      <div className="grid sm:grid-cols-5 gap-x-4 items-end">
        <Field label="Song (mp3 or ogg, 20 MB max)">
          <input name="song" type="file" accept=".mp3,.ogg" required className="file-input w-full" />
        </Field>
        <Field label="Title">
          <input name="title" required maxLength={200} className="input w-full" />
        </Field>
        <Field label="Artist">
          <input name="artist" required maxLength={200} className="input w-full" />
        </Field>
        <Field label="Versions (1 to 5)">
          <input name="versions" type="number" min={1} max={5} step={1} required className="input w-full"
            value={versions} onChange={(e) => setVersions(e.target.valueAsNumber || "")} />
        </Field>
        {/* the generator; without the list, the server takes its latest */}
        {models.length > 0 && (
          <Field label="Model">
            <select name="model" className="select w-full" defaultValue={models.at(-1)} key={models.join()}>
              {[...models].reverse().map((m) => <option key={m}>{m}</option>)}
            </select>
          </Field>
        )}
      </div>

      <Settings />

      <div className="card-actions items-center mt-4">
        <button className="btn btn-primary" disabled={busy}>
          {busy && <span className="loading loading-spinner" />}
          {busy ? "Generating..." : versions ? `Generate ${versions} ${versions === 1 ? "map" : "maps"}` : "Generate"}
        </button>
      </div>
      {error && <div role="alert" className="alert alert-error">{error}</div>}
      {made.length > 0 && (
        <div role="status" className="alert alert-success">
          {/* one child: the alert lays its children out side by side */}
          <div className="w-full space-y-2">
            <div className="flex items-center justify-between gap-4">
              <p>{made[0].artist} - {made[0].title}: {made.length} maps.</p>
              <button type="button" className="btn btn-sm" onClick={() => onPreview(made)}>Preview them together</button>
            </div>
            {made.map((m) => (
              <div key={m.id} className="flex items-center justify-between gap-4">
                <span>Seed {m.settings.seed}: {m.notes} notes</span>
                <a className="btn btn-sm" href={`/api/maps/${m.id}/osz`}>Download the .osz</a>
              </div>
            ))}
          </div>
        </div>
      )}
    </form>
  );
}

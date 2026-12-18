import { useEffect, useState } from "react";

// [name, label, help, min, max, step]
const NUMBERS = [
  ["density", "Density", "notes per grid step: 0.3 sparse, 0.5 dense", 0, 1, 0.01],
  ["sliders", "Sliders", "slider share: usually 0.2 to 0.3", 0, 1, 0.01],
  ["bursts", "Bursts", "burst share: 0 none, 0.08 a few, 0.2 many", 0, 1, 0.01],
  ["combos", "New combos", "share of notes opening a new combo: 0.2 to 0.45", 0, 1, 0.01],
  ["jumps", "Jumps (px)", "average jump size", 1, 1000, 1],
  ["contrast", "Contrast (px)", "difference between calm and intense passages", 1, 1000, 1],
  ["bpm", "BPM", "if the detected BPM is wrong", 30, 600, "any"],
  ["offset", "Offset (ms)", "time of a first beat, with the BPM", undefined, undefined, "any"],
  ["seed", "Seed", "change it for another version of the map", 0, undefined, 1],
];
const CHOICES = [
  ["cross_screen", "Cross screen", "jumps from one edge to the other (yes by default if bpm < 230)"],
  ["triplets", "Triplets", "if 1/3 rhythms are not detected properly"],
];

function errorText(body) {
  const d = body?.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) return d.map((e) => `${e.loc.at(-1)}: ${e.msg}`).join(", ");
  return "something went wrong";
}

function settingsText(settings) {
  return Object.entries(settings)
    .map(([k, v]) => `${k} ${v === true ? "yes" : v === false ? "no" : v}`)
    .join(", ");
}

function Field({ label, help, children }) {
  return (
    <label className="fieldset">
      <span className="fieldset-legend">{label}</span>
      {children}
      {help && <span className="label whitespace-normal">{help}</span>}
    </label>
  );
}

export default function App() {
  const [maps, setMaps] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [last, setLast] = useState(null);
  const [bpm, setBpm] = useState("");

  const load = () =>
    fetch("/api/maps")
      .then((r) => r.json())
      .then(setMaps)
      .catch(() => setError("cannot reach the API"));
  useEffect(() => {
    load();
  }, []);

  async function submit(e) {
    e.preventDefault();
    const form = new FormData(e.target);
    for (const [k, v] of [...form]) if (v === "") form.delete(k);
    setBusy(true);
    setError(null);
    setLast(null);
    try {
      const r = await fetch("/api/maps", { method: "POST", body: form });
      const body = await r.json().catch(() => null);
      if (!r.ok) throw new Error(errorText(body));
      setLast(body);
      load();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="max-w-5xl mx-auto p-6 space-y-8">
      <h1 className="text-3xl font-bold">Carbonator</h1>

      <form onSubmit={submit} className="card bg-base-200 card-body">
        <h2 className="card-title">New map</h2>
        <div className="grid sm:grid-cols-3 gap-x-4">
          <Field label="Song (mp3 or ogg, 20 MB max)">
            <input name="song" type="file" accept=".mp3,.ogg" required className="file-input w-full" />
          </Field>
          <Field label="Title">
            <input name="title" required maxLength={200} className="input w-full" />
          </Field>
          <Field label="Artist">
            <input name="artist" required maxLength={200} className="input w-full" />
          </Field>
        </div>

        <details className="collapse collapse-arrow bg-base-100 mt-2">
          <summary className="collapse-title">Settings (empty = automatic, from the BPM)</summary>
          <div className="collapse-content grid sm:grid-cols-3 gap-x-4">
            {NUMBERS.map(([name, label, help, min, max, step]) => (
              <Field key={name} label={label} help={help}>
                <input name={name} type="number" min={min} max={max} step={step} placeholder={name === "seed" ? "0" : "auto"}
                  className="input w-full" disabled={name === "offset" && !bpm}
                  onChange={name === "bpm" ? (e) => setBpm(e.target.value) : undefined} />
              </Field>
            ))}
            {CHOICES.map(([name, label, help]) => (
              <Field key={name} label={label} help={help}>
                <select name={name} className="select w-full" defaultValue="">
                  <option value="">auto</option>
                  <option value="true">yes</option>
                  <option value="false">no</option>
                </select>
              </Field>
            ))}
          </div>
        </details>

        <div className="card-actions items-center mt-4">
          <button className="btn btn-primary" disabled={busy}>
            {busy && <span className="loading loading-spinner" />}
            {busy ? "Generating..." : "Generate"}
          </button>
        </div>
        {error && <div role="alert" className="alert alert-error">{error}</div>}
        {last && (
          <div role="status" className="alert alert-success">
            <span>{last.artist} - {last.title}: {last.notes} notes.</span>
            <a className="btn btn-sm" href={`/api/maps/${last.id}/osz`}>Download the .osz</a>
          </div>
        )}
      </form>

      <section>
        <h2 className="text-xl font-semibold mb-2">Maps</h2>
        {maps.length === 0 ? (
          <p className="opacity-70">No map yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="table">
              <thead>
                <tr><th>Title</th><th>Artist</th><th>Date</th><th>Notes</th><th>Settings</th><th></th></tr>
              </thead>
              <tbody>
                {maps.map((m) => (
                  <tr key={m.id}>
                    <td>{m.title}</td>
                    <td>{m.artist}</td>
                    <td>{new Date(m.created_at).toLocaleString()}</td>
                    <td>{m.notes}</td>
                    <td className="text-xs">{settingsText(m.settings)}</td>
                    <td><a className="btn btn-sm" href={`/api/maps/${m.id}/osz`}>.osz</a></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}

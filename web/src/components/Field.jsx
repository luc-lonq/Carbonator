export default function Field({ label, help, children }) {
  return (
    <label className="fieldset">
      <span className="fieldset-legend">{label}</span>
      {children}
      {help && <span className="label whitespace-normal">{help}</span>}
    </label>
  );
}

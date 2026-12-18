import LoginButton from "./LoginButton.jsx";

export default function LoginPrompt() {
  return (
    <div className="card bg-base-200 card-body items-start">
      <h2 className="card-title">New map</h2>
      <p>Log in with your osu! account to generate maps.</p>
      <LoginButton />
    </div>
  );
}

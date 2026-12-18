export default function LoginButton({ className = "" }) {
  return (
    <a className={`btn btn-primary ${className}`} href="/api/auth/login">
      Log in with osu!
    </a>
  );
}

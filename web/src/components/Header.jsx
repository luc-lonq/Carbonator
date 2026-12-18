import LoginButton from "./LoginButton.jsx";

// user: undefined while unknown, null when logged out
export default function Header({ user, onLogout }) {
  return (
    <header className="flex items-center justify-between gap-4">
      <h1 className="text-3xl font-bold">Carbonator</h1>
      {user && (
        <div className="flex items-center gap-3">
          <img src={user.avatar_url} alt="" className="size-8 rounded-full" />
          <span>{user.username}</span>
          <button className="btn btn-sm btn-ghost" onClick={onLogout}>Log out</button>
        </div>
      )}
      {user === null && <LoginButton className="btn-sm" />}
    </header>
  );
}

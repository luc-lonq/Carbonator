import LoginButton from "./LoginButton.jsx";

// user: undefined while unknown, null when logged out
export default function Header({ user, onLogout }) {
  // the title goes back to all the maps, the player's name to their profile
  return (
    <header className="flex items-center justify-between gap-4">
      <h1 className="text-3xl font-bold"><a href="#">Carbonator</a></h1>
      {user && (
        <div className="flex items-center gap-3">
          <a href={`#user/${user.id}`} className="btn btn-sm btn-ghost" title="Your maps">
            <img src={user.avatar_url} alt="" className="size-6 rounded-full" />
            {user.username}
          </a>
          <button className="btn btn-sm btn-ghost" onClick={onLogout}>Log out</button>
        </div>
      )}
      {user === null && <LoginButton className="btn-sm" />}
    </header>
  );
}

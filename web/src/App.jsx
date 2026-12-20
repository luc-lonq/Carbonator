import { useEffect, useState } from "react";
import Header from "./components/Header.jsx";
import LoginPrompt from "./components/LoginPrompt.jsx";
import MapForm from "./components/MapForm.jsx";
import MapList from "./components/MapList.jsx";
import Profile from "./components/Profile.jsx";
import Viewer from "./components/Viewer.jsx";

export default function App() {
  const [made, setMade] = useState(0); // how many times maps were made: the list reloads then
  const [user, setUser] = useState(undefined); // undefined while unknown, null when logged out
  const [viewing, setViewing] = useState(null); // the maps shown in the viewer
  const [closed, setClosed] = useState(0); // how many times the viewer was closed: likes may have changed there
  // the page in the address: a reload or the back button keeps it
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const changed = () => setHash(location.hash);
    window.addEventListener("hashchange", changed);
    return () => window.removeEventListener("hashchange", changed);
  }, []);
  const profile = hash.match(/^#user\/(\d+)$/)?.[1]; // the id of the player whose profile is shown

  useEffect(() => {
    fetch("/api/auth/me")
      .then((r) => (r.ok ? r.json() : null))
      .then(setUser)
      .catch(() => setUser(null));
  }, []);

  async function logout() {
    await fetch("/api/auth/logout", { method: "POST" });
    setUser(null);
  }

  return (
    <>
      {/* the viewer takes the whole window; the page stays behind it, hidden, with what was typed in the form */}
      {viewing && <Viewer maps={viewing} loggedIn={!!user} onClose={() => (setViewing(null), setClosed((n) => n + 1))} />}
      <main className={viewing ? "hidden" : "max-w-5xl mx-auto p-6 space-y-8"}>
        <Header user={user} onLogout={logout} />
        {profile ? (
          <Profile id={Number(profile)} me={user} reload={closed} onPreview={setViewing} />
        ) : (
          <>
            {user === null && <LoginPrompt />}
            {user && <MapForm onCreated={() => setMade((n) => n + 1)} onPreview={setViewing} />}
            <MapList key="all" loggedIn={!!user} refresh={made} reload={closed} onPreview={setViewing} />
          </>
        )}
      </main>
    </>
  );
}

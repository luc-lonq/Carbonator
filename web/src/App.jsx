import { useEffect, useState } from "react";
import Header from "./components/Header.jsx";
import LoginPrompt from "./components/LoginPrompt.jsx";
import MapForm from "./components/MapForm.jsx";
import MapList from "./components/MapList.jsx";
import Viewer from "./components/Viewer.jsx";

export default function App() {
  const [made, setMade] = useState(0); // how many times maps were made: the list reloads then
  const [user, setUser] = useState(undefined); // undefined while unknown, null when logged out
  const [viewing, setViewing] = useState(null); // the maps shown in the viewer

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
      {viewing && <Viewer maps={viewing} onClose={() => setViewing(null)} />}
      <main className={viewing ? "hidden" : "max-w-5xl mx-auto p-6 space-y-8"}>
        <Header user={user} onLogout={logout} />
        {user === null && <LoginPrompt />}
        {user && <MapForm onCreated={() => setMade((n) => n + 1)} onPreview={setViewing} />}
        <MapList refresh={made} onPreview={setViewing} />
      </main>
    </>
  );
}

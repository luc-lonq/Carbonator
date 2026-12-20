import { useEffect, useState } from "react";
import MapList from "./MapList.jsx";

// A player and the maps they made; me is the player logged in, if any.
export default function Profile({ id, me, reload, onPreview }) {
  const [player, setPlayer] = useState(undefined); // undefined while loading, null when there is no such player

  useEffect(() => {
    setPlayer(undefined);
    fetch(`/api/users/${id}`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setPlayer)
      .catch(() => setPlayer(null));
  }, [id]);

  if (player === undefined) return <span className="loading loading-spinner" />;
  if (player === null) return <p className="opacity-70">No such player.</p>;
  return (
    <>
      <div className="flex items-center gap-4">
        <img src={player.avatar_url} alt="" className="size-16 rounded-full" />
        <h2 className="text-2xl font-bold">{player.username}</h2>
      </div>
      <MapList key={id} title={me?.id === id ? "Your maps" : "Maps"} user={id} loggedIn={!!me} reload={reload} onPreview={onPreview} />
    </>
  );
}

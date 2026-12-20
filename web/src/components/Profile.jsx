import { useEffect, useState } from "react";
import MapList from "./MapList.jsx";

// A player, the maps they made and those they like; me is the player logged in, if any.
export default function Profile({ id, me, reload, onPreview }) {
  const [player, setPlayer] = useState(undefined); // undefined while loading, null when there is no such player
  const [likes, setLikes] = useState(0); // how many times a map was liked or unliked here: both lists show it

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
      <MapList key={`made ${id}`} title={me?.id === id ? "Your maps" : "Maps"} user={id} loggedIn={!!me} reload={`${reload} ${likes}`}
        onPreview={onPreview} onLike={() => setLikes((n) => n + 1)} />
      <MapList key={`liked ${id}`} title={me?.id === id ? "Maps you like" : "Liked maps"} liked={id} loggedIn={!!me} reload={`${reload} ${likes}`}
        onPreview={onPreview} onLike={() => setLikes((n) => n + 1)} />
    </>
  );
}

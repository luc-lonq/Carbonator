#!/usr/bin/env bash
# Runs on the server, piped over SSH by the deploy job of ci.yml.
# Needs APP_DIR (the server's clone), SHA (the tested commit), WEB_PORT (the port the server's Caddy proxies to)
# and the osu! OAuth application: OSU_CLIENT_ID, OSU_CLIENT_SECRET, OSU_REDIRECT_URI. ci.yml exports them first.
set -euo pipefail

{
cd "$APP_DIR"
COMPOSE="docker compose -f docker-compose.prod.yml"

echo "== Back up the database"
if [ -n "$($COMPOSE ps -q api)" ]; then
  mkdir -p backups
  $COMPOSE exec -T api python -c "import sqlite3; print('\n'.join(sqlite3.connect('storage/maps.db').iterdump()))" \
    > "backups/$(date +%F-%H%M%S).sql"
  # The 10 latest are enough.
  ls -1t backups/*.sql | tail -n +11 | xargs -r rm --
fi

echo "== Update the code to the tested commit"
git fetch origin main
git merge --ff-only "$SHA"

echo "== Rebuild and restart"
$COMPOSE up -d --build
docker image prune -f

echo "== Check the API answers"
for i in $(seq 30); do
  if $COMPOSE exec -T api python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/maps')"; then
    exit 0
  fi
  sleep 2
done
$COMPOSE logs --tail 50 api
exit 1
}

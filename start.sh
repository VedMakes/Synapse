#!/bin/sh
# Gets the newest SYNAPSE into ~/synapse and starts it, on Linux and macOS.
# Your drivers, saved laps and own network are kept. It installs uv (https://docs.astral.sh/uv/)
# if you don't have it, which fetches the right Python and libraries for this folder only.
set -eu
main() {
  branch=feature/io-game
  folder="${SYNAPSE_HOME:-$HOME/synapse}"

  if [ -e "$folder" ] && [ ! -f "$folder/tools/arena.py" ] && [ -n "$(ls -A "$folder")" ]; then
    echo "$folder holds something else. Choose another folder with SYNAPSE_HOME." >&2
    exit 1
  fi
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
  fi
  if [ ! -d "$folder/.git" ]; then # A clone is updated with Git, by its owner.
    mkdir -p "$folder"
    download="$(mktemp)"
    trap 'rm -f "$download"' EXIT
    curl -LsSf "https://github.com/VedMakes/Synapse/archive/refs/heads/$branch.tar.gz" -o "$download"
    keep=
    if [ -f "$folder/participant_code/model.py" ]; then keep='--exclude=*/participant_code/model.py'; fi
    tar -xzf "$download" --strip-components=1 -C "$folder" $keep
    rm -f "$download"
  fi
  cd "$folder"
  exec uv run --extra live tools/play.py
}
main # Only once the whole script has arrived.

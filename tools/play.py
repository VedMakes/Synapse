"""Start the game and the Workshop on this computer, and open the game in the browser."""

from __future__ import annotations

from http.client import HTTPConnection, HTTPException
from pathlib import Path
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
GAME_PORT, WORKSHOP_PORT = 8770, 8766
COMMANDS = {GAME_PORT: ("arena.py", "serve"), WORKSHOP_PORT: ("participant_ui.py",)}
START_S = 60.0  # The first start is slow while a virus scanner reads the new files.


def answers(port: int) -> bool:
    """Return whether the program on this port of this computer answers a browser."""

    connection = HTTPConnection("127.0.0.1", port, timeout=0.5)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        response.read()  # Closing with an unread answer looks like a broken connection to the server.
        return response.status == 200
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def main() -> int:
    started = [
        subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT / "tools" / script), *arguments])
        for port, (script, *arguments) in COMMANDS.items() if not answers(port)
    ]
    try:
        deadline = time.monotonic() + START_S
        while not all(map(answers, COMMANDS)):
            if time.monotonic() > deadline or any(program.poll() is not None for program in started):
                print("SYNAPSE could not start; the reason is above.", file=sys.stderr)
                for program in started:
                    program.terminate()
                return 1
            time.sleep(0.1)
        address = f"http://localhost:{GAME_PORT}"
        print(f"\nSYNAPSE runs at {address}. Keep this window open; press Ctrl+C to stop.\n", flush=True)
        webbrowser.open(address)
        for program in started:
            program.wait()
    except KeyboardInterrupt:  # Ctrl+C reaches the programs too; the Workshop first saves a running training.
        for program in started:
            program.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

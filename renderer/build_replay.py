"""Bundle two SYNAPSE replay JSON files into a standalone 2.5D F1 viewer HTML file."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import re
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from racing_event.trajectory import load_replay


def encode_replay_data(data: dict) -> str:
    """Serialize inert replay script data with HTML delimiters escaped."""
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"))
    return encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


LOCAL_IMPORT = re.compile(r"(?<=from ')\./(?=[^']+')")


def embed_modules(html: str, renderer_dir: Path) -> str:
    """Inline app.js and carry every module it needs, at any depth, inside the import map.

    An embedded module has no folder, so ``./name.js`` imports become plain ``name.js``.
    """

    def read(name: str) -> str:
        return LOCAL_IMPORT.sub("", (renderer_dir / name).read_text(encoding="utf-8"))

    def data_url(source: str) -> str:
        return "data:text/javascript;base64," + base64.b64encode(source.encode("utf-8")).decode("ascii")

    app_js = read("app.js")
    opening, closing = '<script type="importmap">', "</script>"
    before, rest = html.split(opening, 1)
    declared, after = rest.split(closing, 1)
    paths = json.loads(declared)["imports"]
    imports: dict[str, str] = {}
    pending = [app_js]
    while pending:
        for name in re.findall(r"^import .* from '([^']+)';", pending.pop(), flags=re.MULTILINE):
            if name not in imports:
                source = read(paths.get(name, name))
                imports[name] = data_url(source)
                pending.append(source)
    html = before + opening + json.dumps({"imports": imports}) + closing + after
    return html.replace('<script type="module" src="app.js"></script>', f'<script type="module">\n{app_js}\n</script>')


def bundle_replays(racer_a_path: Path, racer_b_path: Path, output_path: Path) -> None:
    if output_path.resolve() in (racer_a_path.resolve(), racer_b_path.resolve()):
        raise ValueError("HTML output must not overwrite an input replay")

    renderer_dir = Path(__file__).resolve().parent

    index_html = (renderer_dir / "index.html").read_text(encoding="utf-8")
    style_css = (renderer_dir / "style.css").read_text(encoding="utf-8")

    data_a = load_replay(racer_a_path)
    data_b = load_replay(racer_b_path)

    # Validate both replays match track
    hash_a = data_a.get("track", {}).get("meta", {}).get("content_hash")
    hash_b = data_b.get("track", {}).get("meta", {}).get("content_hash")
    if hash_a != hash_b:
        raise ValueError(f"Replay track hashes differ ({hash_a} vs {hash_b})")

    # Embed CSS inline
    embedded_css = f"<style>\n{style_css}\n</style>"
    html = re.sub(r'<link rel="stylesheet" href="style\.css">', lambda _: embedded_css, index_html)

    # Embed Replay JSON Data Scripts
    embedded_data = (
        f'<script id="replay-data-a" type="application/json">\n{encode_replay_data(data_a)}\n</script>\n'
        f'<script id="replay-data-b" type="application/json">\n{encode_replay_data(data_b)}\n</script>\n'
    )
    html = html.replace('<!-- 3D canvas', f'{embedded_data}\n  <!-- 3D canvas')

    html = embed_modules(html, renderer_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Bundled standalone 2.5D replay to: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--racer-a", type=Path, required=True, help="Path to Racer A replay JSON")
    parser.add_argument("--racer-b", type=Path, required=True, help="Path to Racer B replay JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output path for standalone HTML file")
    args = parser.parse_args()

    if not args.racer_a.exists():
        parser.error(f"Racer A replay not found: {args.racer_a}")
    if not args.racer_b.exists():
        parser.error(f"Racer B replay not found: {args.racer_b}")

    try:
        bundle_replays(args.racer_a, args.racer_b, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Replay build failed: {exc}\n")


if __name__ == "__main__":
    main()

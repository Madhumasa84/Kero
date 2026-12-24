"""Start the local annotation server (loopback only)."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--suggestions", type=Path)
    parser.add_argument("--subset", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = create_app(
        args.images, args.manifest, args.annotations, args.suggestions, args.subset
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Start the RuleReveal Experiment Dashboard's local API server.

Usage:
    python scripts/serve_dashboard.py

Defaults: binds 127.0.0.1:8000 (never 0.0.0.0 / a public interface unless
--host is explicitly overridden), serving data/generated (menu runs),
matrices/ (the matrix producer's exports), results/j6 (J6 experiment results), and
previews/ (read-only static preview pages) relative to the repository
root.

This process only reads/writes under those four roots (see
src/rulereveal/server.py's ServerPaths) -- it never accepts a client-
supplied filesystem path. Pass --no-previews to disable the static-preview
routes entirely (the live menu-inspection endpoints are unaffected).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import uvicorn  # noqa: E402

from rulereveal.server import ServerPaths, create_app  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address. Defaults to 127.0.0.1 (localhost only).")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "generated")
    parser.add_argument("--matrices-root", type=Path, default=REPO_ROOT / "matrices")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results" / "j6")
    parser.add_argument("--previews-root", type=Path, default=REPO_ROOT / "previews")
    parser.add_argument("--no-previews", action="store_true", help="Disable serving static preview pages.")
    parser.add_argument(
        "--subset-config", type=Path, default=REPO_ROOT / "configs" / "subset_generation.yaml",
        help="Fixed, read-only subset generation config used by the dashboard's Generate tab.",
    )
    parser.add_argument(
        "--scheduling-config", type=Path, default=REPO_ROOT / "configs" / "scheduling_generation.yaml",
        help="Fixed, read-only scheduling generation config used by the dashboard's Generate tab.",
    )
    parser.add_argument(
        "--no-generation", action="store_true",
        help="Disable the dashboard's Generate-tab endpoints entirely (menu inspection/RuleReveal execution are unaffected).",
    )
    parser.add_argument("--menus-per-preview", type=int, default=5, help="Menus per bank shown in freshly generated previews.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"Warning: binding to {args.host!r}, not localhost -- this exposes the dashboard beyond this machine. "
            "Only do this if you understand the exposure.",
            file=sys.stderr,
        )

    args.results_root.mkdir(parents=True, exist_ok=True)
    previews_root = None if args.no_previews else args.previews_root
    subset_config_path = None if args.no_generation else args.subset_config
    scheduling_config_path = None if args.no_generation else args.scheduling_config
    paths = ServerPaths(
        data_root=args.data_root, matrices_root=args.matrices_root, results_root=args.results_root,
        previews_root=previews_root, subset_config_path=subset_config_path,
        scheduling_config_path=scheduling_config_path, menus_per_preview=args.menus_per_preview,
    )
    app = create_app(paths)

    print(f"RuleReveal Experiment Dashboard API: http://{args.host}:{args.port}")
    print(f"  data root:      {args.data_root}")
    print(f"  matrices root:  {args.matrices_root}")
    print(f"  results root:   {args.results_root}")
    print(f"  previews root:  {previews_root if previews_root else '(disabled, --no-previews)'}")
    print(f"  subset config:  {subset_config_path if subset_config_path else '(generation disabled, --no-generation)'}")
    print(f"  scheduling config: {scheduling_config_path if scheduling_config_path else '(generation disabled, --no-generation)'}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

"""Thin zero-dependency CLI entrypoint (`splat-space`) for source checkouts."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

from splat_space.upstream import download_or_verify_suite

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"

BUILD_ROUTES: dict[str, str] = {
    "synthetic2d": "build_synthetic2d.py",
    "nav2d": "build_nav2d.py",
    "ports2d": "build_ports2d.py",
    "scaling": "build_ports2d_scaling.py",
    "bonsai": "build_bonsai3d.py",
    "industrial": "build_industrial3d.py",
}

RUN_ROUTES: dict[str, str] = {
    "synthetic2d": "run_synthetic2d.py",
    "nav2d": "run_nav2d.py",
    "synthetic3d": "run_synthetic3d.py",
    "ports2d": "run_ports2d.py",
    "scaling": "run_ports2d_scaling.py",
    "bonsai": "run_bonsai3d.py",
    "industrial": "run_industrial3d.py",
}

HELP_TEXT = """\
usage: splat-space <command> [target] [args...]

Commands:
  smoke [--live] [args...]         Run $0 mock smoke check by default (pass --live or --models for APIs)
  download [all|bonsai|industrial] [--verify-only]
                                   Download & SHA-256 verify upstream real 3DGS scans
  build <suite> [args...]          Build a benchmark dataset
                                   suites: synthetic2d, nav2d, ports2d, scaling, bonsai, industrial
  run <suite> [args...]            Run a cost-capped benchmark sweep
                                   suites: synthetic2d, nav2d, synthetic3d, ports2d, scaling, bonsai, industrial
  replay [args...]                 Replay official outdoor 3DGS Python traces offline ($0)
  report [args...]                 Build WebGL2 viewer assets and rebuild the HTML/PDF essay

Pass --help after any subcommand to see its script options, e.g.:
  uv run splat-space run industrial --help
"""


def _run_script(script_name: str, extra_args: list[str]) -> None:
    if not SCRIPTS_DIR.is_dir():
        sys.exit(
            "splat-space CLI requires a source checkout (git clone + uv sync); "
            f"expected scripts/ at {SCRIPTS_DIR}"
        )
    script_path = SCRIPTS_DIR / script_name
    if not script_path.exists():
        sys.exit(f"Script not found: {script_path}")
    saved_argv = sys.argv
    try:
        sys.argv = [str(script_path), *extra_args]
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = saved_argv


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(HELP_TEXT, end="")
        return

    cmd, rest = args[0], args[1:]

    if cmd == "smoke":
        if "--live" in rest:
            rest = [a for a in rest if a != "--live"]
        elif (
            "--mock" not in rest
            and "--models" not in rest
            and "-h" not in rest
            and "--help" not in rest
        ):
            rest = ["--mock", *rest]
        _run_script("run_smoke.py", rest)
        return

    if cmd == "download":
        dl_parser = argparse.ArgumentParser(
            prog="splat-space download",
            description="Download and SHA-256 verify upstream real 3DGS scans.",
            allow_abbrev=False,
        )
        dl_parser.add_argument(
            "target",
            nargs="?",
            choices=("all", "bonsai", "industrial"),
            default="all",
            help="Which upstream scan bundle to download or verify (default: all).",
        )
        dl_parser.add_argument(
            "--verify-only",
            action="store_true",
            help="Verify local files against pinned SHA-256 checksums without downloading.",
        )
        dl_args = dl_parser.parse_args(rest)
        sys.exit(download_or_verify_suite(dl_args.target, verify_only=dl_args.verify_only))

    if cmd == "build":
        if not rest or rest[0] in ("-h", "--help"):
            print(f"usage: splat-space build <{'|'.join(BUILD_ROUTES)}> [args...]")
            return
        suite = rest[0]
        if suite not in BUILD_ROUTES:
            sys.exit(f"Unknown build suite {suite!r}. Choose from: {', '.join(BUILD_ROUTES)}")
        _run_script(BUILD_ROUTES[suite], rest[1:])
        return

    if cmd == "run":
        if not rest or rest[0] in ("-h", "--help"):
            print(f"usage: splat-space run <{'|'.join(RUN_ROUTES)}> [args...]")
            return
        suite = rest[0]
        if suite not in RUN_ROUTES:
            sys.exit(f"Unknown run suite {suite!r}. Choose from: {', '.join(RUN_ROUTES)}")
        _run_script(RUN_ROUTES[suite], rest[1:])
        return

    if cmd == "replay":
        _run_script("replay_industrial3d.py", rest)
        return

    if cmd == "report":
        rep_parser = argparse.ArgumentParser(
            prog="splat-space report",
            description="Export WebGL2 assets and generate the interactive essay (HTML + optional PDF).",
            allow_abbrev=False,
        )
        rep_parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
        rep_parser.add_argument("--out-html", type=Path, default=None)
        rep_parser.add_argument("--pdf", action="store_true")
        rep_parser.add_argument(
            "--browser",
            type=str,
            default=None,
            help="Chromium/Chrome/Brave binary or name on PATH for --pdf export (also honors CHROME_PATH).",
        )
        rep_args = rep_parser.parse_args(rest)

        webgl_args = ["--outputs-root", str(rep_args.outputs_root)]
        if rep_args.out_html is not None:
            webgl_args.extend(["--out-dir", str(rep_args.out_html.parent / "webgl_assets")])
        _run_script("build_webgl_assets.py", webgl_args)

        essay_args = ["--outputs-root", str(rep_args.outputs_root)]
        if rep_args.out_html is not None:
            essay_args.extend(["--out-html", str(rep_args.out_html)])
        if rep_args.pdf:
            essay_args.append("--pdf")
        if rep_args.browser is not None:
            essay_args.extend(["--browser", rep_args.browser])
        _run_script("build_essay.py", essay_args)
        return

    sys.exit(f"Unknown command {cmd!r}. Run `splat-space --help` for usage.")


if __name__ == "__main__":
    main()

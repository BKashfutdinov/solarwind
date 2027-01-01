"""Unified CLI for solarwind (Onion-lite interfaces layer).

Subcommands:
  weather  Live SWPC RTSW drivers -> P_dyn, R_mp, regime at a point.
  orbit    SGP4 TLE propagation -> GSM positions + regime.
  plot2d  Magnetopause slice (matplotlib PNG).
  plot3d  3D scene (Three.js HTML) from ``application.scene_builder``.

Run: ``solarwind weather`` / ``python -m solarwind.interfaces.cli.main weather``.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta

from solarwind.application.sim.live_point import run as live_point_run
from solarwind.application.sim.sgp4_orbit import propagate_time_series
from solarwind.infrastructure.viz.plot2d import plot_slice
from solarwind.infrastructure.viz.threejs import build_threejs_html
from solarwind.application.scene_builder import build_scene
from solarwind.infrastructure.ingest.swpc import fetch_wind, fetch_mag
from solarwind.infrastructure.ingest.drivers import fetch_drivers
from solarwind.application.serialization import serialize_scene


def _parse_dt(value):
    return datetime.fromisoformat(value)


def cmd_weather(args):
    pos = (args.x, args.y, args.z)
    result = live_point_run(pos, wind=fetch_wind(), mag=fetch_mag())
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_orbit(args):
    if args.start and args.step_min is not None:
        start = _parse_dt(args.start)
        step = timedelta(minutes=args.step_min)
        end = _parse_dt(args.end) if args.end else None
        points = propagate_time_series(args.tle, start, end=end, step=step,
                                       r_mp_re=args.r_mp)
    elif args.start:
        points = propagate_time_series(args.tle, _parse_dt(args.start), r_mp_re=args.r_mp)
    else:
        print("orbit requires --start (and optionally --step-min/--end)", file=sys.stderr)
        return 2
    for p in points:
        print(f"{p.time.isoformat()} GSM=({p.gsm_re[0]:.3f}, {p.gsm_re[1]:.3f}, "
              f"{p.gsm_re[2]:.3f}) R_E R_mp={p.r_mp_re:.2f} -> {p.regime}")
    return 0


def cmd_plot2d(args):
    plot_slice(p_dyn=args.p_dyn, bz=args.bz, out=args.out)
    return 0


def cmd_plot3d(args):
    if args.json:
        scene = serialize_scene(build_scene(drivers=fetch_drivers()))
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(scene, f, indent=2, default=str)
        print(f"saved {args.out}")
    else:
        scene = serialize_scene(build_scene(drivers_provider=fetch_drivers))
        html = ('<!DOCTYPE html><html><head><meta charset="utf-8">'
                '<title>Three.js scene</title></head><body>' +
                build_threejs_html(scene) + '</body></html>')
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"saved {args.out}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="solarwind")
    sub = parser.add_subparsers(dest="command", required=True)

    w = sub.add_parser("weather", help="Live SWPC drivers -> P_dyn, R_mp, regime")
    w.add_argument("--x", type=float, default=6.6)
    w.add_argument("--y", type=float, default=0.0)
    w.add_argument("--z", type=float, default=0.0)
    w.set_defaults(func=cmd_weather)

    o = sub.add_parser("orbit", help="SGP4 TLE propagation to GSM")
    o.add_argument("--tle", required=True, help="2-line TLE, newline-separated")
    o.add_argument("--start", help="ISO start datetime")
    o.add_argument("--end", help="ISO end datetime")
    o.add_argument("--step-min", type=float)
    o.add_argument("--r-mp", type=float)
    o.set_defaults(func=cmd_orbit)

    p2 = sub.add_parser("plot2d", help="2D magnetopause slice (PNG)")
    p2.add_argument("--p-dyn", type=float, default=2.0)
    p2.add_argument("--bz", type=float, default=0.0)
    p2.add_argument("--out", default="slice.png")
    p2.set_defaults(func=cmd_plot2d)

    p3 = sub.add_parser("plot3d", help="3D scene (Three.js HTML or JSON)")
    p3.add_argument("--out", default="scene.html")
    p3.add_argument("--json", action="store_true")
    p3.set_defaults(func=cmd_plot3d)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

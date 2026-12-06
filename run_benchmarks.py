"""CLI for the seven benchmark methods. Run --mode build before long solves."""
import argparse

from frequency_scuc.benchmark import run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=('build', 'solve'), default='build')
    p.add_argument('--methods', default='all', help='all or comma-separated scuc,fr,efrc,lfrc,mlrc,mlfrc,mlfrc1')
    p.add_argument('--scenarios', default='all', help='all or comma-separated S006,S007,S010,S011,S013,S016')
    p.add_argument('--time-limit', type=float, help='Optional seconds per case; otherwise retain published-run settings.')
    p.add_argument('--mip-gap', type=float, help='Optional relative gap override, e.g. 0.01 means 1%%.')
    p.add_argument('--no-rel-heur-time', type=float, help='Optional NoRelHeurTime override in seconds.')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', help='New/empty output directory; defaults to outputs/<mode>_<UTC timestamp>.')
    args = p.parse_args()
    if args.time_limit is not None and args.time_limit <= 0:
        p.error('--time-limit must be positive')
    if args.mip_gap is not None and not 0 <= args.mip_gap < 1:
        p.error('--mip-gap must be in [0,1)')
    if args.no_rel_heur_time is not None and args.no_rel_heur_time < 0:
        p.error('--no-rel-heur-time must be nonnegative')
    if args.threads < 0 or args.seed < 0:
        p.error('--threads and --seed must be nonnegative')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())

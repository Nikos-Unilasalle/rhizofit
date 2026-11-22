"""Command line: python -m rhizofit IMAGE [--pixel-size UM] [--out results.zip]."""
import argparse
import sys

from . import AnalysisError, __version__, analyze, bundle_zip


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rhizofit', description='Analyse one root cross-section and write a '
                                 'zip of images, charts and tables.')
    ap.add_argument('image', help='micrograph (PNG, JPEG, TIFF or WebP)')
    ap.add_argument('--pixel-size', type=float, default=None, help='micrometres per pixel of the image')
    ap.add_argument('--out', default='rhizofit_results.zip', help='output zip (default: %(default)s)')
    ap.add_argument('--bootstrap', type=int, default=200, help='bootstrap resamples for the boundary intervals')
    ap.add_argument('--version', action='version', version=f'rhizofit {__version__}')
    args = ap.parse_args(argv)
    try:
        result = analyze(args.image, args.pixel_size, n_boot=args.bootstrap,
                         progress=lambda stage, f: print(f'{stage}: {f:.0%}', file=sys.stderr))
    except AnalysisError as exc:
        print(f'rhizofit: {exc}', file=sys.stderr)
        return 1
    with open(args.out, 'wb') as fh:
        fh.write(bundle_zip(result))
    s = result['summary']
    print(f"{s['cells_estimated']} cells estimated ({s['cells_observed']} segmented); results in {args.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

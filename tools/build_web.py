#!/usr/bin/env python3
"""Pack the rhizofit package into web/rhizofit.zip, the archive the web app loads in Pyodide.

Usage: python3 tools/build_web.py
"""
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'web' / 'rhizofit.zip'


def main():
    files = sorted((ROOT / 'rhizofit').glob('*.py'))
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    print(f'wrote {OUT.relative_to(ROOT)} ({len(files)} modules, {OUT.stat().st_size / 1024:.0f} KiB)')


if __name__ == '__main__':
    main()

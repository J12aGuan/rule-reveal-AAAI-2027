#!/usr/bin/env python3
"""Regenerate SHA256SUMS for the package: sha256 of every member except SHA256SUMS itself.

usage: python3 -I post_review/tools/make_sha256sums.py <package root> [--check]

With --check the file is not rewritten; differences from the existing file are listed.
The format matches `shasum -a 256`: "<hex digest>  <path relative to the package root>".
Directories named __pycache__, .venv and .git, and the store categories that are
created during regeneration, are skipped.
"""
import hashlib
import os
import sys

SKIP_DIRS = {'__pycache__', '.venv', '.git', '.pytest_cache'}
SKIP_PREFIXES = ('reference_artifacts/Seed/', 'reference_artifacts/Generated_Input/', 'reference_artifacts/Output/',
                 'benchmark_pipeline/data/generated/', 'benchmark_pipeline/results/', 'agent_runner/_staging/')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = os.path.abspath(sys.argv[1])
    check = '--check' in sys.argv
    rows = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for f in sorted(files):
            rel = os.path.relpath(os.path.join(d, f), root).replace(os.sep, '/')
            if rel == 'SHA256SUMS' or rel.startswith(SKIP_PREFIXES):
                continue
            rows.append((rel, digest(os.path.join(d, f))))
    rows.sort()
    text = ''.join('%s  %s\n' % (h, r) for r, h in rows)
    target = os.path.join(root, 'SHA256SUMS')
    if check:
        old = {}
        if os.path.exists(target):
            for line in open(target, encoding='utf-8').read().splitlines():
                h, _, r = line.partition('  ')
                old[r] = h
        new = dict(rows)
        bad = sorted(r for r in set(old) | set(new) if old.get(r) != new.get(r))
        print('%d members, %d differences' % (len(rows), len(bad)))
        for r in bad:
            print('  ', r)
        return 1 if bad else 0
    with open(target, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print('wrote SHA256SUMS with %d members' % len(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main())

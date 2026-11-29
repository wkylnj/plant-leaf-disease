"""Freeze the local PlantWild subset and audit exact overlap with PlantVillage.

Pixel hash v1 = SHA256(b'RGB\\0' + struct.pack('<II', width, height) + RGB bytes).
All local PlantVillage splits are scanned conservatively because the remote
checkpoint's train/validation split differs slightly from the local split.
No images or absolute paths are written to the public audit artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def image_record(root_and_path):
    root, path = root_and_path
    raw = path.read_bytes()
    with Image.open(path) as image:
        rgb = image.convert('RGB')
        pixel_sha = hashlib.sha256(b'RGB\0' + struct.pack('<II', *rgb.size) + rgb.tobytes()).hexdigest()
    return {'relative_path': path.relative_to(root).as_posix(),
            'file_sha256': hashlib.sha256(raw).hexdigest(),
            'pixel_sha256': pixel_sha, 'bytes': len(raw)}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plantwild-root', type=Path, default=REPO / 'ml/data/raw/plantwild_subset')
    ap.add_argument('--pv-root', type=Path, default=REPO / 'ml/data/processed/plantvillage')
    ap.add_argument('--out-dir', type=Path, default=REPO / 'ml/artifacts/plantwild_cv_protocol')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    t0 = perf_counter()
    target_paths = sorted(p for c in args.plantwild_root.iterdir() if c.is_dir()
                          for p in c.iterdir() if p.suffix.lower() in EXTS)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        target = list(pool.map(image_record, ((args.plantwild_root, p) for p in target_paths)))
    if len(target) < 7000:
        raise RuntimeError(f'Unexpected incomplete target subset: {len(target)}')
    manifest = {'dataset': 'PlantWild v1 mapped local subset',
                'pixel_hash_algorithm': 'sha256_rgb_v1', 'n': len(target),
                'class_counts': dict(sorted(Counter(r['relative_path'].split('/')[0] for r in target).items())),
                'items': target}
    write_json(args.out_dir / 'expected_manifest.json', manifest)
    target_by_hash = defaultdict(list)
    for row in target:
        target_by_hash[row['pixel_sha256']].append(row['relative_path'])
    source_paths = sorted(p for split in ('train', 'val', 'test')
                          for p in (args.pv_root / split).rglob('*') if p.suffix.lower() in EXTS)
    source_cache = args.out_dir / '_source_hash_cache.json'
    # This cache is private/local; final public artifact stores only intersecting hashes.
    if source_cache.exists():
        cached = json.loads(source_cache.read_text(encoding='utf-8'))
        if len(cached) != len(source_paths):
            raise RuntimeError('Source cache count differs; inspect cache before rerunning.')
        source = cached
        print(f'[audit] source cache {len(source)}', flush=True)
    else:
        source = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for idx, row in enumerate(pool.map(image_record, ((args.pv_root, p) for p in source_paths)), 1):
                source.append(row)
                if idx % 5000 == 0:
                    print(f'[audit] PlantVillage {idx}/{len(source_paths)} {perf_counter()-t0:.1f}s', flush=True)
        write_json(source_cache, source)
    matches = defaultdict(list)
    for row in source:
        if row['pixel_sha256'] in target_by_hash:
            matches[row['pixel_sha256']].append(row['relative_path'])
    provenance = {'source_dataset': 'local PlantVillage all available splits',
                  'source_splits': ['train', 'val', 'test'], 'source_n': len(source),
                  'source_split_counts': dict(sorted(Counter(r['relative_path'].split('/')[0] for r in source).items())),
                  'target_n': len(target), 'matched_unique_hashes': len(matches),
                  'matched_target_n': sum(len(target_by_hash[h]) for h in matches),
                  'conservative_scope': 'all PV splits, not only the original checkpoint training subset',
                  'intersection_only': True,
                  'limitation': 'Exact decoded RGB matches only; near duplicates, crops and resized copies may remain.'}
    source_hashes = {'pixel_hash_algorithm': 'sha256_rgb_v1',
                     'pixel_sha256': sorted(matches), 'provenance': provenance}
    write_json(args.out_dir / 'source_overlap_hashes.json', source_hashes)
    duplicate_groups = [paths for paths in target_by_hash.values() if len(paths) > 1]
    report = {**provenance, 'unique_target_pixel_hashes': len(target_by_hash),
              'pixel_duplicate_groups': len(duplicate_groups),
              'conflicting_pixel_groups': sum(len({p.split('/')[0] for p in g}) > 1 for g in duplicate_groups),
              'duplicates': duplicate_groups,
              'source_overlap': [{'pixel_sha256': h, 'target_paths': target_by_hash[h],
                                  'source_paths': matches[h]} for h in sorted(matches)]}
    write_json(args.out_dir / 'overlap_audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('duplicates', 'source_overlap')}, ensure_ascii=False), flush=True)
    print(f'[audit] elapsed {perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()

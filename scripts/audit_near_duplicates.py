"""Read-only, model-free near-duplicate audit of frozen PlantWild / legacy PlantDoc.

Only writes JSON, CSV and contact-sheet PNGs under _kaggle_out/near_duplicate_audit.
No training, prediction, image deletion, split reassignment or source-image export.
Requires Python 3.10+, Pillow, numpy. Run from any directory; paths are repo-relative.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import random
import struct
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / '_kaggle_out/near_duplicate_audit'
PW_PROTOCOL = REPO / '_kaggle_out/plantwild_cv_v1/plantwild_swin_cv'
PD_AUDIT = REPO / 'ml/artifacts/plantdoc_cv_duplicate_audit.json'
# Frozen independently of labels, folds and model predictions.
THRESHOLDS = dict(phash_radius=8, dhash_radius=4, strong_phash=6,
                  strong_dhash=6, rgb_rmse=0.035, rgb_mae=0.025,
                  gray_correlation=0.995, mean_color_l2=0.025,
                  log_aspect_difference=0.02, min_gray_std=0.04)
LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_x = np.arange(32, dtype=np.float64)
_k = np.arange(8, dtype=np.float64)[:, None]
DCT = np.cos(math.pi / 32 * (_x + 0.5) * _k)
DCT[0] *= math.sqrt(1 / 32)
DCT[1:] *= math.sqrt(2 / 32)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def hash64(bits):
    return int.from_bytes(np.packbits(bits.reshape(-1), bitorder='big').tobytes(), 'big')


def features(rgb):
    """No EXIF transpose, rotations, crop alignment, mirroring or color correction."""
    gray32 = np.asarray(rgb.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = DCT @ gray32 @ DCT.T
    phash = hash64(low > np.median(low))  # all 8x8 including DC: exactly 64 bits
    gray9 = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    dhash = hash64(gray9[:, 1:] > gray9[:, :-1])
    thumb = np.asarray(rgb.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
    return phash, dhash, thumb


def pair_metrics(a, b, size_a, size_b, phash_a, phash_b, dhash_a, dhash_b):
    x, y = a.astype(np.float64) / 255, b.astype(np.float64) / 255
    delta = x - y
    gx, gy = x @ np.array([0.299, 0.587, 0.114]), y @ np.array([0.299, 0.587, 0.114])
    sx, sy = float(gx.std()), float(gy.std())
    corr = float(np.mean((gx - gx.mean()) * (gy - gy.mean())) / (sx * sy)) if sx * sy > 1e-14 else 0.0
    return dict(phash_distance=(phash_a ^ phash_b).bit_count(),
                dhash_distance=(dhash_a ^ dhash_b).bit_count(),
                rgb_rmse=float(np.sqrt(np.mean(delta ** 2))), rgb_mae=float(np.mean(np.abs(delta))),
                gray_correlation=max(-1.0, min(1.0, corr)),
                mean_color_l2=float(np.linalg.norm(x.mean(axis=(0, 1)) - y.mean(axis=(0, 1)))),
                log_aspect_difference=abs(math.log((size_a[0] / size_a[1]) / (size_b[0] / size_b[1]))),
                min_gray_std=min(sx, sy))


def strong(m):
    t = THRESHOLDS
    return (m['phash_distance'] <= t['strong_phash'] and m['dhash_distance'] <= t['strong_dhash']
            and m['rgb_rmse'] <= t['rgb_rmse'] and m['rgb_mae'] <= t['rgb_mae']
            and m['gray_correlation'] >= t['gray_correlation']
            and m['mean_color_l2'] <= t['mean_color_l2']
            and m['log_aspect_difference'] <= t['log_aspect_difference']
            and m['min_gray_std'] >= t['min_gray_std'])


def candidate_blocks(phashes, dhashes, block_size):
    """Exact exhaustive upper triangle, bounded BxB arrays; no approximate indexing."""
    n = len(phashes)
    p, d = np.asarray(phashes, dtype=np.uint64), np.asarray(dhashes, dtype=np.uint64)
    for i in range(0, n, block_size):
        for j in range(i, n, block_size):
            xp = p[i:i + block_size, None] ^ p[None, j:j + block_size]
            xd = d[i:i + block_size, None] ^ d[None, j:j + block_size]
            hp = LUT[xp.view(np.uint8).reshape(*xp.shape, 8)].sum(axis=2, dtype=np.uint16)
            hd = LUT[xd.view(np.uint8).reshape(*xd.shape, 8)].sum(axis=2, dtype=np.uint16)
            ii, jj = np.nonzero((hp <= THRESHOLDS['phash_radius']) | (hd <= THRESHOLDS['dhash_radius']))
            for u, v in zip(ii.tolist(), jj.tolist()):
                if i + u < j + v:
                    yield i + u, j + v


def protocol(dataset):
    if dataset == 'plantwild':
        root = REPO / 'ml/data/raw/plantwild_subset'
        audit = load_json(PW_PROTOCOL / 'data_audit.json')
        with (PW_PROTOCOL / 'folds.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        retained = {r['relative_path']: r for r in audit['items'] if r['status'] == 'retained'}
        assert len(rows) == len(retained) == 7182
        assert set(retained) == {r['relative_path'] for r in rows}
        for r in rows:
            r['fold'], r['true_index'], r['healthy'] = int(r['fold']), int(r['true_index']), int(r['healthy'])
            old = retained[r['relative_path']]
            assert (r['pixel_sha256'], r['sample_id'], r['fold'], r['true_class']) == (old['pixel_sha256'], old['file_sha256'], old['fold'], old['true_class'])
            r['expected_file_sha256'] = old['file_sha256']
            r['expected_pixel_sha256'] = old['pixel_sha256']
        provenance = dict(kind='archived retained folds, exact file and RGB hashes verified on current local bytes',
                          n_scanned_mapped=audit['n_scanned_mapped'], status_counts=audit['status_counts'])
        sources = [PW_PROTOCOL / 'folds.csv', PW_PROTOCOL / 'data_audit.json']
    else:
        root = REPO / 'ml/data/raw/plantdoc'
        sources = [PD_AUDIT, REPO / 'ml/src/eval_crossdomain.py', REPO / 'ml/src/finetune_plantdoc.py',
                   REPO / 'ml/runs/swin_t_224_15ep/classes.json']
        tree = ast.parse(sources[1].read_text(encoding='utf-8-sig'))
        mapping = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.AnnAssign)
                       and isinstance(n.target, ast.Name) and n.target.id == 'PLANTDOC_TO_PV_FOLDER')
        classes = load_json(sources[3])
        # Compile only the existing pure split function, not model/torch imports.
        tree = ast.parse(sources[2].read_text(encoding='utf-8-sig'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_stratified_folds')
        scope = dict(defaultdict=defaultdict, random=random)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(sources[2]), 'exec'), scope)
        items, rows = [], []
        for split in ('train', 'test'):
            for cls in sorted(p for p in (root / split).iterdir() if p.is_dir()):
                label = mapping.get(cls.name)
                if label not in classes:
                    continue
                for path in sorted(cls.glob('*.jpg')):
                    with Image.open(path) as im:
                        im.verify()
                    items.append((path, classes.index(label), cls.name))
                    rows.append(dict(relative_path=path.relative_to(root).as_posix(), true_class=label,
                                     true_index=classes.index(label), healthy=int(label.endswith('_healthy')),
                                     official_split=split))
        folds = scope['make_stratified_folds'](items, 5, 42)
        for r, fold in zip(rows, folds):
            r['fold'] = fold
        old = load_json(PD_AUDIT)
        assert len(rows) == old['summary']['n_items'] == 2920
        assert dict(Counter(folds)) == {r['fold']: r['n_val'] for r in old['summary']['folds']}
        lookup = {r['relative_path']: r for r in rows}
        # Validate all archived exact groups' membership and fold reconstruction.
        for group in old['file_or_pixel_union_duplicates']['groups']:
            for item in group['items']:
                assert lookup[item['path']]['fold'] == item['fold']
        provenance = dict(kind='legacy seed42 folds reconstructed from current source; current enumeration and all five sizes match prior exact audit; historical per-item bytes/folds were not archived',
                          n_scanned_mapped=2920, official_split_counts=dict(Counter(r['official_split'] for r in rows)))
    provenance['source_files'] = {p.relative_to(REPO).as_posix(): sha(p.read_bytes()) for p in sources}
    return root, rows, provenance


def extract_one(args):
    root, row = args
    path = root / row['relative_path']
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert('RGB')
        width, height = rgb.size
        pixel = sha(b'RGB\0' + struct.pack('<II', width, height) + rgb.tobytes())
        phash, dhash, thumb = features(rgb)
    file_hash = sha(raw)
    if 'expected_file_sha256' in row:
        assert row['expected_file_sha256'] == file_hash, path
        assert row['expected_pixel_sha256'] == pixel, path
    record = {k: v for k, v in row.items() if not k.startswith('expected_')}
    record.update(path=path.relative_to(REPO).as_posix(), file_sha256=file_hash, pixel_sha256=pixel,
                  width=width, height=height, phash64=f'{phash:016x}', dhash64=f'{dhash:016x}')
    record['sample_id'] = file_hash
    return record, phash, dhash, thumb


def self_test(root, rows, block_size):
    result = dict(seed=20261201, positives=[], negatives=[], retrieval={})
    for row in rows[:8]:
        with Image.open(root / row['relative_path']) as im:
            base = im.convert('RGB')
        variants = [('resize_0.6', base.resize((max(1, round(base.width * .6)), max(1, round(base.height * .6))), Image.Resampling.LANCZOS))]
        buf = io.BytesIO()
        base.save(buf, format='JPEG', quality=90)
        with Image.open(io.BytesIO(buf.getvalue())) as im:
            variants.append(('jpeg_quality90', im.convert('RGB')))
        p, d, a = features(base)
        for name, variant in variants:
            q, e, b = features(variant)
            metrics = pair_metrics(a, b, base.size, variant.size, p, q, d, e)
            hit = metrics['phash_distance'] <= 8 or metrics['dhash_distance'] <= 4
            result['positives'].append(dict(path=row['relative_path'], transform=name, retrieved=hit,
                                            strong_candidate=strong(metrics), **metrics))
            assert hit, f'Positive retrieval failed: {row["relative_path"]} {name}'
    rng = np.random.default_rng(20261201)
    randoms = []
    for _ in range(20):
        image = Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)).resize((256, 256), Image.Resampling.BICUBIC)
        randoms.append(features(image))
    for i in range(len(randoms)):
        for j in range(i + 1, len(randoms)):
            p, d, a = randoms[i]
            q, e, b = randoms[j]
            metrics = pair_metrics(a, b, (256, 256), (256, 256), p, q, d, e)
            assert not strong(metrics), f'Independent random false strong match: {i}, {j}'
    result['negative_pairs'] = 190
    result['negative_strong_candidates'] = 0
    # Test multi-block upper-triangle retrieval against a direct pair loop, including close hashes.
    ps = [int(x) for x in rng.integers(0, 2**64 - 1, 35, dtype=np.uint64)]
    ds = [int(x) for x in rng.integers(0, 2**64 - 1, 35, dtype=np.uint64)]
    ps += [ps[0] ^ 0xff, ps[1] ^ 0x1ff, ps[2]]
    ds += [ds[0] ^ 0x1f, ds[1] ^ 0xf, ds[2]]
    expected = {(i, j) for i in range(len(ps)) for j in range(i + 1, len(ps))
                if (ps[i] ^ ps[j]).bit_count() <= 8 or (ds[i] ^ ds[j]).bit_count() <= 4}
    actual = set(candidate_blocks(ps, ds, 7))
    assert actual == expected
    result['retrieval'] = dict(exhaustive_comparison_passed=True, test_block_size=7, pairs=len(actual))
    result['positive_retrieved'] = sum(r['retrieved'] for r in result['positives'])
    result['positive_strong_candidates'] = sum(r['strong_candidate'] for r in result['positives'])
    result['passed'] = True
    return result


def groups(records, pairs):
    parent = list(range(len(records)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for pair in pairs:
        if pair['tier'] not in ('strong_candidate', 'exact_rgb_or_file'):
            continue
        a, b = find(pair['i']), find(pair['j'])
        parent[max(a, b)] = min(a, b)
    members = defaultdict(list)
    for i in range(len(records)):
        members[find(i)].append(i)
    output = []
    for indices in members.values():
        if len(indices) < 2:
            continue
        ids = sorted(records[i]['path'] + '\0' + records[i]['pixel_sha256'] for i in indices)
        output.append(dict(group_id='candidate_' + sha('\n'.join(ids).encode())[:20],
                           status='proposed_only_requires_review_before_CV', indices=indices,
                           paths=[records[i]['path'] for i in indices],
                           cross_fold=len({records[i]['fold'] for i in indices}) > 1,
                           cross_label=len({records[i]['true_class'] for i in indices}) > 1))
    return output


def contacts(name, records, pairs, limit):
    rank = sorted(pairs, key=lambda p: (p['tier'] != 'strong_candidate', not p['cross_fold'], p['rgb_rmse'], p['phash_distance'], p['i'], p['j']))
    # Prioritize new strong pairs, then include low-pHash rejected examples and cross-label examples.
    selected = [p for p in rank if p['tier'] == 'strong_candidate'][:limit]
    seen = {p['pair_id'] for p in selected}
    extras = sorted([p for p in pairs if p['tier'] == 'review_candidate'], key=lambda p: (not p['cross_label'], p['phash_distance'], p['rgb_rmse']))[:8]
    selected += [p for p in extras if p['pair_id'] not in seen]
    try:
        font = ImageFont.truetype('arial.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    manifests = []
    for page, start in enumerate(range(0, len(selected), 8), 1):
        subset = selected[start:start + 8]
        canvas = Image.new('RGB', (1000, 8 * 200), 'white')
        draw = ImageDraw.Draw(canvas)
        for row, pair in enumerate(subset):
            y = row * 200
            for col, key in enumerate(('i', 'j')):
                record = records[pair[key]]
                with Image.open(REPO / record['path']) as im:
                    rgb = im.convert('RGB')
                    rgb.thumbnail((260, 160), Image.Resampling.LANCZOS)
                    canvas.paste(rgb, (col * 300, y))
                draw.text((col * 300, y + 162), f"index {pair[key]} fold {record['fold']}", fill='black', font=font)
            desc = f"{pair['pair_id']}\n{pair['tier']}\npH {pair['phash_distance']} dH {pair['dhash_distance']}\nRMSE {pair['rgb_rmse']:.4f}\ncorr {pair['gray_correlation']:.5f}\ncross-fold {pair['cross_fold']}\ncross-label {pair['cross_label']}"
            draw.multiline_text((610, y + 3), desc, fill='black', font=font, spacing=3)
        target = OUT / f'{name}_contacts_{page:02d}.png'
        canvas.save(target)
        manifests.append(dict(file=target.relative_to(REPO).as_posix(), pairs=[p['pair_id'] for p in subset]))
    return manifests


def audit(name, args):
    started = time.perf_counter()
    root, rows, provenance = protocol(name)
    tests = self_test(root, rows, args.block_size)
    records, phashes, dhashes, thumbs = [], [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, (record, p, d, thumb) in enumerate(pool.map(extract_one, ((root, r) for r in rows)), 1):
            records.append(record)
            phashes.append(p)
            dhashes.append(d)
            thumbs.append(thumb)
            if count % 1000 == 0:
                print(f'[{name}] decoded {count}/{len(rows)} {time.perf_counter() - started:.1f}s', flush=True)
    feature_seconds = time.perf_counter() - started
    pairs = []
    for i, j in candidate_blocks(phashes, dhashes, args.block_size):
        if len(pairs) >= args.max_candidates:
            raise RuntimeError('Candidate safety cap reached: audit incomplete, raise --max-candidates deliberately; no silent truncation.')
        a, b = records[i], records[j]
        metrics = pair_metrics(thumbs[i], thumbs[j], (a['width'], a['height']), (b['width'], b['height']),
                               phashes[i], phashes[j], dhashes[i], dhashes[j])
        exact = a['file_sha256'] == b['file_sha256'] or a['pixel_sha256'] == b['pixel_sha256']
        tier = 'exact_rgb_or_file' if exact else 'strong_candidate' if strong(metrics) else 'review_candidate'
        pairs.append(dict(pair_id=f'{name}:{i}:{j}', i=i, j=j, path_a=a['path'], path_b=b['path'],
                          pixel_sha256_a=a['pixel_sha256'], pixel_sha256_b=b['pixel_sha256'],
                          file_sha256_a=a['file_sha256'], file_sha256_b=b['file_sha256'],
                          fold_a=a['fold'], fold_b=b['fold'], class_a=a['true_class'], class_b=b['true_class'],
                          cross_fold=a['fold'] != b['fold'], cross_label=a['true_class'] != b['true_class'],
                          both_healthy=bool(a['healthy'] and b['healthy']), tier=tier, **metrics))
    pairs.sort(key=lambda p: (p['i'], p['j']))
    candidate_groups = groups(records, pairs)
    sheets = contacts(name, records, pairs, args.contact_pairs)
    summary = dict(n_samples=len(records), n_classes=len({r['true_class'] for r in records}),
                   fold_counts=dict(sorted(Counter(r['fold'] for r in records).items())),
                   exhaustive_unordered_pairs=len(records) * (len(records) - 1) // 2,
                   candidate_pairs=len(pairs), cross_fold_pairs=sum(p['cross_fold'] for p in pairs),
                   cross_label_pairs=sum(p['cross_label'] for p in pairs),
                   candidate_groups=len(candidate_groups),
                   feature_and_self_test_seconds=feature_seconds,
                   elapsed_seconds=time.perf_counter() - started)
    for tier in ('exact_rgb_or_file', 'strong_candidate', 'review_candidate'):
        subset = [p for p in pairs if p['tier'] == tier]
        summary[tier] = dict(pairs=len(subset), cross_fold_pairs=sum(p['cross_fold'] for p in subset),
                             cross_label_pairs=sum(p['cross_label'] for p in subset),
                             cross_fold_cross_label_pairs=sum(p['cross_fold'] and p['cross_label'] for p in subset),
                             affected_samples=len({p[k] for p in subset for k in ('i', 'j')}),
                             both_healthy_pairs=sum(p['both_healthy'] for p in subset))
    stable_manifest = [{k: r[k] for k in ('path', 'file_sha256', 'pixel_sha256', 'fold', 'true_class', 'phash64', 'dhash64')} for r in records]
    result = dict(schema_version=1, dataset=name, root=root.relative_to(REPO).as_posix(),
                  interpretation='Candidates are evidence for review, not proof of same leaf or same acquisition. Proposed components are not applied folds.',
                  algorithm=dict(phash='LANCZOS 32x32 Pillow L; orthonormal DCT-II 8x8 including DC; > median all64; row-major MSB first',
                                 dhash='LANCZOS 9x8 Pillow L; right > left; row-major MSB first',
                                 thumbnail='LANCZOS RGB64x64 normalized to [0,1]; aligned full-frame; no EXIF transpose',
                                 retrieval='Complete upper-triangle union: pHash Hamming<=8 OR dHash Hamming<=4, all classes mixed',
                                 complexity='O(N^2) Hamming work, O(N*64*64*3 + B^2 + candidate_count) storage; no NxN allocation; candidate cap fails loudly',
                                 block_size=args.block_size, max_candidates=args.max_candidates,
                                 excluded_scope='PlantVillage54381 not scanned; no cross-dataset retrieval, rotations, flips, crop/feature alignment, same-plant inference'),
                  thresholds=THRESHOLDS, provenance=provenance,
                  runtime=dict(python=sys.version, numpy=np.__version__, pillow=pillow_version,
                               workers=args.workers, script_sha256=sha(Path(__file__).read_bytes())),
                  manifest_sha256=sha(json.dumps(stable_manifest, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()),
                  self_test=tests, summary=summary, records=records, pairs=pairs,
                  proposed_groups=candidate_groups, contact_sheets=sheets)
    save_json(OUT / f'{name}_audit.json', result)
    save_json(OUT / f'{name}_summary.json', {k: result[k] for k in ('dataset', 'summary', 'manifest_sha256', 'thresholds', 'self_test', 'contact_sheets')})
    with (OUT / f'{name}_pairs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]) if pairs else ['pair_id'])
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps(dict(dataset=name, **summary), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['plantwild', 'plantdoc'], default=['plantwild'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--block-size', type=int, default=256)
    parser.add_argument('--max-candidates', type=int, default=200000)
    parser.add_argument('--contact-pairs', type=int, default=24)
    args = parser.parse_args()
    if min(args.workers, args.block_size, args.max_candidates) <= 0 or args.contact_pairs < 0:
        parser.error('workers, block-size and max-candidates must be positive; contact-pairs nonnegative')
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        audit(name, args)


if __name__ == '__main__':
    main()

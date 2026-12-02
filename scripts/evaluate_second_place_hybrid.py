"""Audit ten new IMU arms, reuse verified ToF arms, and compare complete OOF.

This importer never changes either source experiment or interprets partial
training as a five-fold result. It uses the existing strict reference auditor
after constructing a new package with explicit routed logit IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from import_winner_experiments import extract_archive
from train_second_place_hybrid import ROOT, VARIANTS, dump, prediction_frame
from cmi_project.evaluation import PROBABILITY_COLUMNS, cmi_metrics, evaluate_oof_frames, write_fold_predictions, _checked_predictions
from cmi_project.second_place_evaluation import check_arm, causal_decode, read_aligned_logits
from cmi_project.validation import load_fold_manifest


def audit_merged_archive(archive: Path, destination: Path, name: str, source_url: str):
    record = ROOT / f'experiments/results/{name}.json'
    if record.exists():
        raise ValueError('Preserve prior experiment records.')
    extract_archive(archive.resolve(), destination)
    manifest = load_fold_manifest(ROOT / 'configs/folds.csv')
    imported_manifest = load_fold_manifest(destination / 'configs/folds.csv')
    expected_data = json.loads((ROOT / 'configs/data_source_hashes.json').read_text())
    actual_data = json.loads((destination / 'data_source_check.json').read_text())
    if (manifest.fingerprint != imported_manifest.fingerprint or actual_data.get('status') != 'verified'
            or actual_data.get('files') != expected_data['files']):
        raise ValueError('Training inputs/fixed folds differ from frozen local evidence.')
    arms = sorted(destination.glob('outputs/second_place/*/*/*/fold_*/provenance.json'))
    if not arms:
        raise ValueError('No reference training artifacts found.')
    run = arms[0].parents[3]
    if any(p.parents[3] != run for p in arms):
        raise ValueError('Archive must contain exactly one experiment root.')
    metadata_path = run / 'cache/metadata.csv'
    metadata = pd.read_csv(metadata_path)
    if not metadata.sequence_id.is_unique or set(metadata.sequence_id) != set(manifest.table.sequence_id):
        raise ValueError('Cache metadata does not cover the fixed sequence index.')
    aligned = metadata.set_index('sequence_id').loc[manifest.table.sequence_id]
    if any(not np.array_equal(aligned[k], manifest.table[k]) for k in ('subject', 'gesture', 'fold')):
        raise ValueError('Cache metadata disagrees with fixed folds.')
    result = {'status': 'verified', 'source_url': source_url,
        'archive_sha256': sha(archive),
        'metadata_sha256': sha(metadata_path),
        'folds_sha256': manifest.fingerprint,
        'training_inputs': actual_data['files'], 'arms': [], 'scenarios': {},
        'orders': [42, 142, 242], 'online_score': None,
        'protocol': 'Independent sequence baseline; causal joint history reported separately. No pseudo-label weight updates.'}
    audited = {}
    for path in arms:
        metrics, ids, logits, labels = check_arm(path.parent, manifest, metadata)
        key = (metrics['architecture'], metrics['variant'], metrics['fold'])
        if key in audited or path.parent != run / key[0] / key[1] / f'fold_{key[2]}':
            raise ValueError('Duplicate or misplaced arm evidence.')
        audited[key] = (ids, logits, labels)
        result['arms'].append(metrics)
    folds = sorted({k[2] for k in audited})
    architectures = sorted({k[0] for k in audited})
    if any((a, v, f) not in audited for a in architectures for v in VARIANTS for f in folds):
        raise ValueError('Requested folds must finish all four sensor variants before routed comparison.')
    result.update(folds=folds, architectures=architectures,
        scope='full fixed five-fold development OOF' if folds == list(range(5)) else 'partial held-out folds; not five-fold CV')
    for scenario in ('observed', 'aux_dropout50', 'imu_only'):
        baseline, candidate, history, rows = {}, {}, {seed: {} for seed in result['orders']}, []
        for fold in folds:
            ids, first, labels = audited[(architectures[0], 'imu', fold)]
            meta = metadata.set_index('sequence_id').loc[ids].reset_index(names='sequence_id')
            drop = np.array([scenario == 'imu_only' or (scenario == 'aux_dropout50' and
                int(hashlib.sha256(str(sid).encode()).hexdigest()[:8], 16) % 2 == 0) for sid in ids])
            full = ~meta.tof_missing.to_numpy() & ~drop
            rot = meta.rotation_missing.to_numpy()
            logit_list = []
            for arch in architectures:
                combined = np.zeros_like(first)
                for variant, (use_full, missing_rot) in VARIANTS.items():
                    arm_ids, arm_logits, arm_labels = audited[(arch, variant, fold)]
                    if arm_labels != labels:
                        raise ValueError('Ensemble joint ontology mismatch.')
                    mask = (full == use_full) & (rot == missing_rot)
                    combined[mask] = arm_logits[arm_ids.get_indexer(ids)][mask]
                logit_list.append(combined)
            logits = np.mean(logit_list, axis=0)
            saved_dir = run / 'routed' / scenario / f'fold_{fold}'
            saved_ids, saved_logits = read_aligned_logits(saved_dir, metadata, fold)
            if not np.allclose(logits, saved_logits[saved_ids.get_indexer(ids)], atol=1e-6, rtol=0):
                raise ValueError('Saved routing differs from the audited model branches.')
            frame = prediction_frame(meta, logits, labels, manifest.fingerprint)
            candidate[fold] = _checked_predictions(manifest, fold, frame, require_fingerprint=True)
            saved = _checked_predictions(manifest, fold, pd.read_csv(saved_dir / 'predictions.csv'), require_fingerprint=True)
            if (not np.array_equal(candidate[fold].predicted_gesture, saved.predicted_gesture)
                    or not np.allclose(candidate[fold][PROBABILITY_COLUMNS], saved[PROBABILITY_COLUMNS], atol=1e-6, rtol=0)):
                raise ValueError('Saved routed predictions differ from reconstructed decisions.')
            old = pd.read_csv(ROOT / f'outputs/winner_comparison/candidate/routed/{scenario}/oof_predictions.csv')
            baseline[fold] = _checked_predictions(manifest, fold, old[old.fold == fold], require_fingerprint=True)
            old_metrics = cmi_metrics(baseline[fold].gesture, baseline[fold].predicted_gesture)
            new_metrics = cmi_metrics(candidate[fold].gesture, candidate[fold].predicted_gesture)
            saved_metrics = json.loads((saved_dir / 'metrics.json').read_text(encoding='utf-8'))
            if any(not np.isclose(new_metrics[k], saved_metrics[k], atol=1e-12, rtol=0) for k in new_metrics):
                raise ValueError('Reported routed metric mismatch.')
            rows.append({'fold': fold, 'sequences': len(frame), 'old': old_metrics, 'new': new_metrics,
                         'delta': new_metrics['score'] - old_metrics['score']})
            write_fold_predictions(manifest, fold, frame, destination / f'comparison/{scenario}/fold_{fold}/predictions.csv')
            for seed in result['orders']:
                decoded, overflow = causal_decode(ids, logits, meta.set_index('sequence_id').subject,
                                                  labels, manifest.fingerprint, seed + fold)
                history[seed][fold] = decoded
                path = destination / f'comparison/{scenario}/seed_{seed}/fold_{fold}'
                write_fold_predictions(manifest, fold, decoded, path / 'predictions.csv')
                decoded[['sequence_id', 'arrival_position']].to_csv(path / 'arrival_order.csv', index=False)
                rows[-1].setdefault('history', {})[str(seed)] = {'overflow_fallbacks': overflow,
                    **cmi_metrics(meta.gesture, decoded.predicted_gesture)}
        result['scenarios'][scenario] = {'folds': rows}
        if folds == list(range(5)):
            for label, frames in [('old', baseline), ('new', candidate),
                                  *[(f'history_{seed}', history[seed]) for seed in result['orders']]]:
                result['scenarios'][scenario][label] = evaluate_oof_frames(manifest, frames,
                    destination / f'comparison/{scenario}/{label}/evaluation', experiment_name=f'{name}_{scenario}_{label}')
    dump(destination / 'import_check.json', result)
    dump(record, result)
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_hybrid(provenance, original):
    expected = {'hybrid_experiment': 'base_imu_official_group_loss_v1',
                'architecture': 'base', 'epochs': 50, 'batch_size': 32,
                'optimizer': 'Adam lr=.001 wd=.0001',
                'scheduler': '10% step warmup, cosine', 'mixup_alpha': .5,
                'phase_loss_weight': 1., 'gradient_clip_norm': 1.,
                'auxiliary_loss': {'macro9_weight': .5, 'binary_weight': .1,
                    'targets': 'training joint soft Mixup targets collapsed by gesture; no extra label smoothing'}}
    if any(provenance.get(k) != v for k, v in expected.items()):
        raise ValueError('Hybrid loss or unchanged training settings differ from the registered trial.')
    if provenance.get('variant') not in ('imu', 'imu_rot'):
        raise ValueError('Only the two new IMU variants are permitted.')
    for key in ('joint_labels', 'train_sequence_ids', 'train_subjects',
                'validation_sequence_ids', 'validation_subjects', 'fold',
                'variant', 'architecture', 'folds_sha256', 'seed'):
        if provenance.get(key) != original.get(key):
            raise ValueError(f'Hybrid/original per-fold {key} differs.')
    if provenance.get('seed') != 42 + provenance['fold']:
        raise ValueError('Original per-fold seed differs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--original-import', type=Path,
        default=ROOT / 'outputs/kaggle_training/imported/second_place_base_five_fold_merged_v1')
    parser.add_argument('--original-record', type=Path,
        default=ROOT / 'experiments/results/second_place_base_five_fold_merged_v1.json')
    parser.add_argument('--launch-record', type=Path,
        default=ROOT / 'experiments/results/second_place_hybrid_training_v1.json')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--source-url', required=True)
    args = parser.parse_args()
    work = (ROOT / args.work_dir).resolve()
    destination = (ROOT / args.output_dir).resolve()
    if ((ROOT / 'outputs/second_place').resolve() not in work.parents or work.exists()
            or (ROOT / 'outputs/kaggle_training/imported').resolve() not in destination.parents
            or destination.exists() or Path(args.name).name != args.name
            or any(c in args.name for c in '\\/:')
            or (ROOT / f'experiments/results/{args.name}.json').exists()):
        raise ValueError('Preserve prior evidence and use fresh experiment directories/name.')
    launch, original = read(args.launch_record), read(args.original_record)
    if (args.source_url != launch['source_url'] or original['status'] != 'verified'
            or original['folds'] != list(range(5)) or original['architectures'] != ['base']):
        raise ValueError('Use the exact registered hybrid version and full verified base control.')
    # Verify immutable source bytes against the original complete merge manifest.
    original_root = args.original_import.resolve()
    manifest_path = original_root / 'merge_provenance.json'
    original_provenance = read(manifest_path)
    for item in original_provenance['copied_files']:
        path = (original_root / item['path']).resolve()
        if original_root not in path.parents or sha(path) != item['sha256']:
            raise ValueError('Original copied artifact bytes changed.')
    work.mkdir(parents=True)
    extracted = work / 'new_imu_original_download'
    extract_archive(args.archive.resolve(), extracted)
    arms = sorted(extracted.glob('outputs/second_place/*/base/*/fold_*/provenance.json'))
    expected = {(v, f) for v in ('imu', 'imu_rot') for f in range(5)}
    if len(arms) != 10 or not arms or any(p.parents[3] != arms[0].parents[3] for p in arms):
        raise ValueError('The new archive must contain all ten IMU arms in one run.')
    new_run = arms[0].parents[3]
    old_runs = sorted(original_root.glob('outputs/second_place/*/cache/metadata.csv'))
    if len(old_runs) != 1:
        raise ValueError('Original complete base root is ambiguous.')
    old_run = old_runs[0].parent.parent
    metadata_path = new_run / 'cache/metadata.csv'
    if sha(metadata_path) != original['metadata_sha256']:
        raise ValueError('New original-row metadata differs from complete base control.')
    for name in ('folds.csv', 'folds.meta.json', 'data_source_hashes.json'):
        if sha(extracted / 'configs' / name) != sha(ROOT / 'configs' / name):
            raise ValueError('New fixed input config bytes differ.')
    if read(extracted / 'data_source_check.json')['files'] != original['training_inputs']:
        raise ValueError('New raw training input bytes differ.')
    manifest = load_fold_manifest(ROOT / 'configs/folds.csv')
    metadata = pd.read_csv(metadata_path)
    import torch
    torch.set_num_threads(2)
    audited, new_audit = {}, []
    seen = set()
    for path in arms:
        p = read(path)
        key = (p['variant'], p['fold'])
        if key not in expected or key in seen or path.parent != new_run / 'base' / key[0] / f'fold_{key[1]}':
            raise ValueError('Duplicate, misplaced, or unexpected IMU arm.')
        seen.add(key)
        old_path = old_run / 'base' / key[0] / f'fold_{key[1]}'
        validate_hybrid(p, read(old_path / 'provenance.json'))
        metrics, ids, logits, labels = check_arm(path.parent, manifest, metadata)
        audited[key] = (ids, logits, labels)
        new_audit.append(metrics)
    if seen != expected:
        raise ValueError('Missing IMU fold/variant.')
    # Audit original models again, including controls, before copying ToF arms.
    for variant in VARIANTS:
        for fold in range(5):
            metrics, ids, logits, labels = check_arm(old_run / 'base' / variant / f'fold_{fold}', manifest, metadata)
            if (variant, fold) not in audited:
                audited[(variant, fold)] = (ids, logits, labels)
    dump(work / 'new_imu_audit.json', {'status': 'verified', 'arms': new_audit,
        'source_url': args.source_url, 'archive_sha256': sha(args.archive)})
    package = work / 'package'
    combined_run = package / 'outputs/second_place/hybrid_imu_group_loss_merged_v1'
    combined_run.mkdir(parents=True)
    shutil.copytree(extracted / 'configs', package / 'configs')
    shutil.copy2(extracted / 'data_source_check.json', package / 'data_source_check.json')
    shutil.copytree(new_run / 'cache', combined_run / 'cache')
    copied = []
    for variant in VARIANTS:
        selected_run = new_run if variant in ('imu', 'imu_rot') else old_run
        for fold in range(5):
            directory = selected_run / 'base' / variant / f'fold_{fold}'
            target = combined_run / directory.relative_to(selected_run)
            shutil.copytree(directory, target)
            for path in directory.rglob('*'):
                if path.is_file():
                    copied_path = target / path.relative_to(directory)
                    digest = sha(path)
                    if sha(copied_path) != digest:
                        raise ValueError('Copied arm evidence changed.')
                    copied.append({'source': 'new_imu' if variant in ('imu', 'imu_rot') else 'original_tof',
                        'fold': fold, 'variant': variant, 'path': copied_path.relative_to(package).as_posix(), 'sha256': digest})
    for fold in range(5):
        ids, first, labels = audited[('imu', fold)]
        meta = metadata.set_index('sequence_id').loc[ids].reset_index(names='sequence_id')
        for scenario in ('observed', 'aux_dropout50', 'imu_only'):
            drop = np.array([scenario == 'imu_only' or (scenario == 'aux_dropout50' and
                int(hashlib.sha256(str(sid).encode()).hexdigest()[:8], 16) % 2 == 0) for sid in ids])
            full, rot = ~meta.tof_missing.to_numpy() & ~drop, meta.rotation_missing.to_numpy()
            logits = np.zeros_like(first)
            for variant, (use_full, missing_rot) in VARIANTS.items():
                arm_ids, arm_logits, arm_labels = audited[(variant, fold)]
                if arm_labels != labels or set(arm_ids) != set(ids):
                    raise ValueError('Cross-arm joint axis or validation coverage differs.')
                mask = (full == use_full) & (rot == missing_rot)
                logits[mask] = arm_logits[arm_ids.get_indexer(ids)][mask]
            frame = prediction_frame(meta, logits, labels, manifest.fingerprint)
            directory = combined_run / 'routed' / scenario / f'fold_{fold}'
            write_fold_predictions(manifest, fold, frame, directory / 'predictions.csv')
            np.save(directory / 'joint_logits.npy', logits)
            np.save(directory / 'joint_sequence_ids.npy', ids.to_numpy(dtype=str))
            dump(directory / 'metrics.json', cmi_metrics(meta.gesture, frame.predicted_gesture))
    provenance = {'protocol': 'Only IMU metric-group training losses changed; unchanged original ToF arms reused by fold. No online pseudo-label updates.',
        'new_imu': {'source_url': args.source_url, 'archive_sha256': sha(args.archive), 'archive_bytes': args.archive.stat().st_size,
                    'launch_record_sha256': sha(args.launch_record), 'code_sha256': launch['code_sha256']},
        'original_base': {'record_sha256': sha(args.original_record), 'merge_manifest_sha256': sha(manifest_path),
                          'source_batches': original_provenance['source_batches']}, 'copied_files': copied}
    dump(package / 'merge_provenance.json', provenance)
    archive = work / 'hybrid_merged_experiments.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in package.rglob('*'):
            if path.is_file():
                bundle.write(path, path.relative_to(package).as_posix())
    audit_name = args.name + '_routing_audit'
    result = audit_merged_archive(archive, destination, audit_name, args.source_url)
    record_path = ROOT / f'experiments/results/{args.name}.json'
    result['scope'] = 'Full fixed-five-fold development IMU auxiliary-loss ablation with unchanged original ToF arms'
    result['hybrid_merge_provenance'] = provenance
    result['matched_second_place_base'] = {}
    for scenario, values in result['scenarios'].items():
        control = original['scenarios'][scenario]
        # Replay unchanged control routing/history rather than trusting scores
        # copied from a JSON. Original routed logits already matched arm checks
        # at the complete import, and their exact bytes were verified above.
        replay = {method: [] for method in ('new', 'history_42', 'history_142', 'history_242')}
        for fold in range(5):
            directory = old_run / 'routed' / scenario / f'fold_{fold}'
            saved = _checked_predictions(manifest, fold, pd.read_csv(directory / 'predictions.csv'), require_fingerprint=True)
            replay['new'].append(cmi_metrics(saved.gesture, saved.predicted_gesture))
            ids, logits = read_aligned_logits(directory, metadata, fold)
            labels = audited[('imu', fold)][2]
            subjects = metadata.set_index('sequence_id').subject
            for seed in (42, 142, 242):
                decoded, overflow = causal_decode(ids, logits, subjects, labels, manifest.fingerprint, seed + fold)
                checked = _checked_predictions(manifest, fold, decoded, require_fingerprint=True)
                replay[f'history_{seed}'].append(cmi_metrics(checked.gesture, checked.predicted_gesture))
        for method, scores in replay.items():
            for key in scores[0]:
                if (not np.isclose(np.mean([s[key] for s in scores]), control[method]['fold_mean'][key], atol=1e-12, rtol=0)
                        or not np.isclose(np.std([s[key] for s in scores], ddof=1), control[method]['fold_std'][key], atol=1e-12, rtol=0)):
                    raise ValueError('Matched base control replay differs from verified mean/sampleSD.')
        comparison = {}
        for method in ('new', 'history_42', 'history_142', 'history_242'):
            comparison[method] = {'base_fold_mean': control[method]['fold_mean'],
                'base_fold_std': control[method]['fold_std'],
                'hybrid_fold_mean': values[method]['fold_mean'], 'hybrid_fold_std': values[method]['fold_std'],
                'delta_fold_mean': {k: values[method]['fold_mean'][k] - control[method]['fold_mean'][k]
                                    for k in values[method]['fold_mean']}}
        result['matched_second_place_base'][scenario] = comparison
    dump(record_path, result)
    dump(destination / 'import_check.json', result)
    print('Hybrid comparison verified:', record_path, flush=True)


if __name__ == '__main__':
    main()

"""Export an offline Kaggle notebook to train the IMU branches of our method."""
import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--architectures', nargs='+', choices=['base'], default=['base'])
    parser.add_argument('--run-name', default='hybrid_imu_group_loss_v1')
    parser.add_argument('--notebook-name', default='cmi-second-place-hybrid-imu.ipynb')
    args = parser.parse_args()
    if set(args.folds) != set(range(5)):
        raise ValueError('The registered hybrid IMU ablation requires all five folds.')
    if set(args.folds) - set(range(5)) or len(set(args.folds)) != len(args.folds):
        raise ValueError('Use unique fixed folds 0..4.')
    if (Path(args.run_name).name != args.run_name or any(c in args.run_name for c in '\\/:')
            or Path(args.notebook_name).name != args.notebook_name or not args.notebook_name.endswith('.ipynb')):
        raise ValueError('Use plain run and notebook file names.')
    stream = io.BytesIO()
    files = [*sorted((ROOT / 'src/cmi_project').rglob('*.py')),
             ROOT / 'scripts/train_second_place_hybrid.py', ROOT / 'scripts/run_winner_experiments.py',
             *[ROOT / 'configs' / name for name in ['folds.csv', 'folds.meta.json', 'second_place_source.json', 'data_source_hashes.json']]]
    source = json.loads((ROOT / 'configs/second_place_source.json').read_text())
    files += [ROOT / 'src/cmi_project/vendor/second_place' / name for name in ['README.md', 'UPSTREAM.md', 'requirements.txt']]
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    encoded = base64.b64encode(stream.getvalue()).decode()
    setup = f'''import base64, io, zipfile, sys, subprocess, hashlib, json
from pathlib import Path
project = Path('/kaggle/working/cmi_second_place_hybrid')
project.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(base64.b64decode('{encoded}'))) as bundle:
    bundle.extractall(project)
sys.path.insert(0, str(project / 'src'))
from cmi_project.second_place import load_reference
reference = load_reference(project / 'src/cmi_project/vendor/second_place', project / 'configs/second_place_source.json')
server = next(Path('/kaggle/input').rglob('cmi_inference_server.py'))
data_dir = server.parent.parent
import torch
assert torch.cuda.is_available(), 'A CUDA GPU is required for this 50-epoch training run.'
print('SOURCE COMMIT', reference.provenance['commit'], flush=True)
print('CUDA', torch.cuda.get_device_name(), 'torch', torch.__version__, flush=True)
print('FIXED FOLDS', hashlib.sha256((project / 'configs/folds.csv').read_bytes()).hexdigest(), flush=True)
print('TRAINING DATA DIRECTORY', data_dir, flush=True)
'''
    training = f'''command = [sys.executable, '-s', '-u', str(project / 'scripts/train_second_place_hybrid.py'),
    '--data-dir', str(data_dir), '--output', str(project / 'outputs/second_place' / {args.run_name!r}),
    '--device', 'cuda', '--folds', *{[str(f) for f in args.folds]!r},
    '--architectures', *{args.architectures!r}, '--variants', 'imu', 'imu_rot', '--epochs', '50', '--batch-size', '32']
subprocess.run(command, cwd=project, check=True)
print('Training completed for the requested folds.', flush=True)
'''
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [
            '# Our method\n',
            'Train two IMU branches for 50 epochs on each of five participant folds.\n',
            'The score measures both gesture group and target status, so we train the IMU branches to predict both.\n',
            'Loss = joint CE + phase CE + 0.5 × nine-group CE + 0.1 × binary BCE.\n',
            'Evaluation pairs the trained IMU branches with the baseline ToF checkpoints.\n',
            f'Model code by Yamato Arai at commit `{source["commit"]}`.\n']},
            *[{'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
               'source': text.splitlines(keepends=True)} for text in [setup, training]]]}
    out = ROOT / 'outputs/second_place/notebooks'
    out.mkdir(parents=True, exist_ok=True)
    path = out / args.notebook_name
    path.write_text(json.dumps(notebook, indent=1), encoding='utf-8')
    print(path, path.stat().st_size)


if __name__ == '__main__':
    main()

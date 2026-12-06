"""Run the declared CNN v2 plan (reports/cnn-v2-plan.json) step by step, one GPU job at a time.

Each step is skipped when its report already exists, so the script can be restarted safely.
It stops before the test split: the single final test evaluation is run separately.

    & ./.venv/Scripts/python.exe scripts/run_cnn_v2_plan.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

PYTHON = sys.executable
SHARED = ['--optimizer', 'adamw', '--weight-decay', '0.01', '--schedule', 'cosine', '--warmup-epochs', '5',
          '--label-smoothing', '0.1', '--augmentation', 'strong', '--tta', '--device', 'cuda']
CNN = SHARED + ['--epochs', '100', '--patience', '30']
VARIANT_TAG = {'standard': 'opt', 'sqrt-weighted': 'optsqrt'}
C1_REPORT = Path('reports/cnn-standard-v1')


def metrics(report):
    return json.loads((Path(report) / 'metrics.json').read_text(encoding='utf-8'))


def score(report):
    m = metrics(report)
    return m['macro_f1'], m['accuracy']


def wait_for(report, label, filename='metrics.json'):
    path = Path(report) / filename
    if not path.exists():
        print(f'Waiting for {label} ({report}) to finish ...', flush=True)
    while not path.exists():
        time.sleep(30)


def run(name, command, report):
    if (Path(report) / 'metrics.json').exists():
        print(f'== {name}: already complete ({report})', flush=True)
        return
    print(f'== {name}: starting\n   {" ".join(command)}', flush=True)
    started = time.time()
    subprocess.run(command, check=True)
    print(f'== {name}: finished in {(time.time() - started) / 60:.1f} min, '
          f'validation macro-F1 {score(report)[0]:.4f}, accuracy {score(report)[1]:.4f}', flush=True)


def cnn_command(variant, tag, seed, init_from=None):
    command = [PYTHON, '-m', 'leaflab', 'cnn', '--variant', variant, *CNN, '--seed', str(seed),
               '--out', f'runs/cnn-{tag}', '--report', f'reports/cnn-{tag}']
    if init_from:
        command += ['--init-from', init_from]
    return command


def main():
    wait_for('reports/cnn-opt-v2', 'E1 (started in its own terminal)')
    print(f'== E1: validation macro-F1 {score("reports/cnn-opt-v2")[0]:.4f}', flush=True)
    run('E2 square-root class weights', cnn_command('sqrt-weighted', 'optsqrt-v2', 42), 'reports/cnn-optsqrt-v2')
    wait_for('reports/external-pldd-up', 'the PLDD-UP duplicate audit', 'audit.json')
    run('P pretraining on PLDD-UP',
        [PYTHON, '-m', 'leaflab', 'cnn-pretrain', '--variant', 'standard', *SHARED, '--epochs', '30',
         '--patience', '30', '--seed', '42', '--external', 'reports/external-pldd-up',
         '--out', 'runs/cnn-pretrain-pldd', '--report', 'reports/cnn-pretrain-pldd'],
        'reports/cnn-pretrain-pldd')
    better = max(['standard', 'sqrt-weighted'], key=lambda v: score(f'reports/cnn-{VARIANT_TAG[v]}-v2'))
    print(f'== E3 uses the {better} loss (better of E1/E2 on validation)', flush=True)
    run('E3 pretrained initialisation', cnn_command(better, 'pre-v2', 42, 'runs/cnn-pretrain-pldd'),
        'reports/cnn-pre-v2')
    candidates = {'E1': ('standard', None, 'opt'), 'E2': ('sqrt-weighted', None, 'optsqrt'),
                  'E3': (better, 'runs/cnn-pretrain-pldd', 'pre')}
    reports = {name: f'reports/cnn-{tag}-v2' for name, (_, _, tag) in candidates.items()}
    winner = max(reports, key=lambda name: score(reports[name]))
    c1 = score(C1_REPORT)
    print('== Validation scores (macro-F1, accuracy): ' + ', '.join(
        f'{name} {score(r)[0]:.4f}/{score(r)[1]:.4f}' for name, r in reports.items())
        + f', C1 {c1[0]:.4f}/{c1[1]:.4f}', flush=True)
    if score(reports[winner]) <= c1:
        print('== No v2 configuration beat C1: adding seeds 7 and 21 of C1 (plan fallback)', flush=True)
        seeds = {}
        for seed in (7, 21):
            seeds[seed] = f'standard-v1-seed{seed}'
            run(f'C1 seed {seed}',
                [PYTHON, '-m', 'leaflab', 'cnn', '--variant', 'standard', '--seed', str(seed), '--device', 'cuda',
                 '--out', f'runs/cnn-{seeds[seed]}', '--report', f'reports/cnn-{seeds[seed]}'],
                f'reports/cnn-{seeds[seed]}')
        models = ['runs/cnn-standard-v1'] + [f'runs/cnn-{seeds[s]}' for s in (7, 21)]
    else:
        variant, init_from, tag = candidates[winner]
        print(f'== Selected {winner}; training seeds 7 and 21', flush=True)
        for seed in (7, 21):
            run(f'{winner} seed {seed}', cnn_command(variant, f'{tag}-v2-seed{seed}', seed, init_from),
                f'reports/cnn-{tag}-v2-seed{seed}')
        models = [f'runs/cnn-{tag}-v2'] + [f'runs/cnn-{tag}-v2-seed{s}' for s in (7, 21)]
    ensemble_report = 'reports/cnn-final-ensemble-val'
    run('3-seed ensemble on validation',
        [PYTHON, '-m', 'leaflab', 'cnn-evaluate', '--models', *models, '--split', 'val',
         '--report', ensemble_report, '--device', 'cuda'], ensemble_report)
    Path('reports/cnn-final-selection.json').write_text(json.dumps({
        'selected_configuration': winner if score(reports[winner]) > c1 else 'C1 (fallback)',
        'validation_scores': {name: dict(zip(('macro_f1', 'accuracy'), score(r))) for name, r in reports.items()},
        'c1_validation': dict(zip(('macro_f1', 'accuracy'), c1)),
        'final_models': models, 'ensemble_validation': dict(zip(('macro_f1', 'accuracy'), score(ensemble_report))),
        'test_evaluated': False}, indent=2) + '\n', encoding='utf-8')
    print('== Plan complete up to the final test evaluation. See reports/cnn-final-selection.json', flush=True)


if __name__ == '__main__':
    main()

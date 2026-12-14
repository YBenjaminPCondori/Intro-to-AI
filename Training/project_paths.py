"""Read-only project and artifact path resolution; never creates or moves artifacts."""
from pathlib import Path
import os
import json
import hashlib

COLAB_PROJECT_ROOT = Path('/content/drive/MyDrive/Colab Notebooks/Education/Introduction-to-Artificial-Intelligence')
MODEL_IDS = ('cnn', 'mlp', 'svm', 'logistic_regression', 'random_forest', 'xgboost', 'rnn', 'bilstm')

def is_project_root(path):
    path = Path(path)
    return all((path / name).is_dir() for name in ('Data', 'Training', 'outputs'))

def project_root():
    explicit = os.environ.get('INTRO_AI_PROJECT_ROOT')
    if explicit is not None:
        if not explicit.strip():
            raise ValueError('INTRO_AI_PROJECT_ROOT is empty')
        root = Path(explicit).expanduser().resolve()
        if not is_project_root(root):
            raise FileNotFoundError(f'Invalid INTRO_AI_PROJECT_ROOT: {root}; expected Data, Training and outputs')
        return root
    here = Path.cwd().resolve()
    roots = {p.resolve() for p in (here, *here.parents, COLAB_PROJECT_ROOT) if is_project_root(p)}
    if len(roots) != 1:
        raise FileNotFoundError(f'Expected exactly one project root containing Data, Training and outputs; found {sorted(map(str, roots))}')
    return roots.pop()

def unique_existing(candidates, *, required=True, identical_files=False):
    paths = list(dict.fromkeys(Path(p).expanduser().resolve() for p in candidates if p is not None and str(p).strip()))
    found = [p for p in paths if p.exists()]
    if len(found) > 1:
        if identical_files and all(p.is_file() for p in found):
            hashes = set()
            for path in found:
                with path.open('rb') as stream:
                    hashes.add(hashlib.file_digest(stream, 'sha256').hexdigest())
            if len(hashes) == 1:
                return found[0]
        raise ValueError(f'Ambiguous artifact paths: {found}')
    if found:
        return found[0]
    if required:
        raise FileNotFoundError(f'Required input missing; checked {paths}')
    return paths[0] if paths else None

def unique_item(items, purpose):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f'{purpose}: expected exactly one match, found {len(items)}')
    return items[0]

def audio_root(environment_variable, candidates=None):
    explicit = os.environ.get(environment_variable)
    if explicit is not None:
        if not explicit.strip():
            raise ValueError(f'{environment_variable} is empty')
        path = Path(explicit).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f'{environment_variable}: {path}')
        return path
    root = project_root() / 'Data'
    if candidates is None:
        candidates = ([root / 'MLAAD_10pct' / 'fake', root / 'MLAAD_10pct']
                      if environment_variable == 'MLAAD_SYNTHETIC_AUDIO_DIR'
                      else [root / 'genuine_audio', root / 'bona_fide'])
    paths = list(dict.fromkeys(Path(p).expanduser().resolve() for p in candidates if p))
    found = [p for p in paths if p.is_dir()]
    # A container and its fake/ subtree are one dataset; choose the explicit audio subtree.
    found = [p for p in found if not any(q != p and p in q.parents for q in found)]
    return unique_existing(found or paths)

def model_output(model, root=None):
    if model not in MODEL_IDS:
        raise ValueError(f'Unknown model identifier: {model}')
    root = Path(root) if root is not None else project_root()
    canonical = root / 'outputs' / model
    if model == 'random_forest':
        # Verified historical storage; never relocate trained models or trial tables.
        return unique_existing([canonical, root / 'outputs' / 'pca' / model], required=False)
    return canonical

def svm_baseline_output(root=None):
    # This notebook historically writes its independent baseline at outputs/{models,tables,figures}.
    # Later SVM cache-based trials use outputs/svm. These are distinct experiments, not aliases.
    return (Path(root) if root is not None else project_root()) / 'outputs'

def analysis_code():
    explicit = os.environ.get('INTRO_AI_ANALYSIS_CODE')
    if explicit is not None and not explicit.strip():
        raise ValueError('INTRO_AI_ANALYSIS_CODE is empty')
    path = Path(explicit).expanduser().resolve() if explicit else project_root() / 'Training' / 'Analysis'
    if not (path / 'analysis_common.py').is_file():
        raise FileNotFoundError(f'analysis_common.py missing from {path}')
    return path

def analysis_output(root=None):
    root = Path(root) if root is not None else project_root()
    explicit = os.environ.get('INTRO_AI_ANALYSIS_OUTPUT_ROOT')
    path = Path(explicit).expanduser() if explicit is not None else root / 'outputs' / 'analysis'
    if not str(explicit).strip() or not path.is_absolute():
        raise ValueError('INTRO_AI_ANALYSIS_OUTPUT_ROOT must be a nonempty absolute directory')
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    if not any(p.is_dir() for p in (path, *path.parents)):
        raise FileNotFoundError(path)
    return path.resolve()

def existing_override(name, default, *, directory=False, optional=False):
    value = os.environ.get(name)
    if value is not None and not value.strip():
        raise ValueError(f'{name} is empty')
    path = Path(value).expanduser().resolve() if value is not None else Path(default)
    if not (path.is_dir() if directory else path.is_file()):
        if optional and value is None:
            return None
        raise FileNotFoundError(f'{name}: {path}')
    return path

def compatible_protocol(output_root, cache_id, protocol):
    """Reuse verified full-run serialization, including historical omission of smoke:false."""
    def digest(p):
        return hashlib.sha256(json.dumps({'cache_id': cache_id, 'protocol': p}, sort_keys=True).encode('utf-8')).hexdigest()[:16]
    def effective(p):
        return {k: v for k, v in p.items() if k != 'smoke'}
    matches = {}
    for path in (Path(output_root) / 'runs').glob('*/configs/*.json'):
        payload = json.loads(path.read_text(encoding='utf-8'))
        old = payload.get('protocol')
        if payload.get('cache_id') != cache_id or not isinstance(old, dict):
            continue
        if old.get('smoke', False) is not False or effective(old) != effective(protocol):
            continue
        run_id = digest(old)
        if payload.get('run_id') != run_id or path.parents[1].name != run_id:
            raise ValueError(f'Historical run fingerprint mismatch: {path}')
        matches[run_id] = old
    if len(matches) > 1:
        raise ValueError(f'Ambiguous compatible full runs: {sorted(matches)}')
    return dict(next(iter(matches.values()))) if matches else dict(protocol)

def recurrent_final(model, root=None):
    """Resolve a final checkpoint against its saved cache and verified selected configuration."""
    output = model_output(model, root)
    summary = output / 'configs' / 'preparation_summary.json'
    if not summary.is_file():
        return None, None
    prep = json.loads(summary.read_text(encoding='utf-8'))
    cache = output / 'cache' / prep['cache_id']
    if not (cache / 'feature_config.json').is_file():
        return None, None
    if json.loads((cache / 'feature_config.json').read_text(encoding='utf-8')) != prep:
        raise ValueError(f'Preparation/cache metadata mismatch: {cache}')
    finals = []
    for run_dir in (output / 'runs').glob('*'):
        config = run_dir / 'configs' / '10_final_selected_config.json'
        modern = config.is_file()
        if not modern:
            config = run_dir / 'configs' / '03_selected_config.json'
        if not config.is_file():
            continue
        payload = json.loads(config.read_text(encoding='utf-8'))
        if not modern and ('output_width' not in payload or 'configuration' in payload):
            continue
        if payload.get('model') != model or payload.get('cache_id') != prep['cache_id']:
            continue
        protocol = payload.get('protocol', {})
        run_id = hashlib.sha256(json.dumps({'cache_id': prep['cache_id'], 'protocol': protocol}, sort_keys=True).encode()).hexdigest()[:16]
        if payload.get('run_id') != run_id or config.parents[1].name != run_id:
            raise ValueError(f'Final configuration fingerprint mismatch: {config}')
        pattern = f'{model}_10_final*.keras' if modern else f'{model}_final*.keras'
        finals += list((config.parents[1] / 'models').glob(pattern))
    if not finals:
        return None, None
    return unique_existing(finals), cache

def sibling_test_metrics(model, protocol, root=None):
    output = model_output(model, root)
    prep = json.loads((output / 'configs' / 'preparation_summary.json').read_text(encoding='utf-8'))
    old = compatible_protocol(output, prep['cache_id'], protocol)
    run = hashlib.sha256(json.dumps({'cache_id': prep['cache_id'], 'protocol': old}, sort_keys=True).encode()).hexdigest()[:16]
    return output / 'runs' / run / 'metrics' / '10_test_metrics.json'

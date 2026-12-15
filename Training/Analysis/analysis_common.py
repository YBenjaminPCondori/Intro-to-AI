"""Shared helpers for the INM701 analysis notebooks.

Paths and provenance, non-destructive outputs and execution status, recording identity, manifests and caches,
statistics (thin wrappers over SciPy, scikit-learn and statsmodels) and the original audio pipeline.
Nothing here modifies manifests, caches or models.
"""
<<<<<<< Updated upstream
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import project_paths
=======
>>>>>>> Stashed changes
import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COLAB_PROJECT_ROOT = Path('/content/drive/MyDrive/Colab Notebooks/Education/Introduction-to-Artificial-Intelligence')
SPLITS = ('train', 'validation', 'test')
CLASS_NAMES = {0: 'bona_fide', 1: 'synthetic'}
SEED, BOOTSTRAP, CONFIDENCE = 42, 2000, 0.95
Z = stats.norm.ppf(0.5 + CONFIDENCE / 2)
# Original feature pipeline shared by every model family; override with INTRO_AI_PREPROCESSING='{"sample_rate": 16000}'.
PREPROCESSING = {'sample_rate': 22050, 'seconds': 5.0, 'n_mfcc': 40, 'n_fft': 1024, 'hop_length': 220, 'win_length': 551, 'n_mels': 128}
PREPROCESSING.update(json.loads(os.environ.get('INTRO_AI_PREPROCESSING', '{}')))
ROOT_FOLDERS = {'genuine_audio', 'bona_fide', 'fake', 'mlaad_10pct'}
LFS_PREFIX = b'version https://git-lfs.github.com/spec/v1'


class DependencyError(RuntimeError):
    """A required input is missing, unreadable or invalid; the investigation is recorded as pending."""


# --------------------------------------------------------------------------- paths, provenance and validation
def project_root():
<<<<<<< Updated upstream
    return project_paths.project_root()
=======
    if os.environ.get('INTRO_AI_PROJECT_ROOT'):
        return Path(os.environ['INTRO_AI_PROJECT_ROOT']).expanduser().resolve()
    here = Path.cwd().resolve()
    return next((c for c in [here, *here.parents] if (c / 'outputs').is_dir()), COLAB_PROJECT_ROOT)
>>>>>>> Stashed changes


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(payload):
    return hashlib.sha256(json.dumps(jsonable(payload), sort_keys=True).encode()).hexdigest()[:16]


def is_lfs_pointer(path):
    with open(path, 'rb') as handle:
        return handle.read(len(LFS_PREFIX)) == LFS_PREFIX


def require(path, purpose):
    path = Path(path)
    if not path.exists():
        raise DependencyError(f'{purpose}: missing {path}')
    if path.is_file() and (path.stat().st_size == 0 or is_lfs_pointer(path)):
        raise DependencyError(f'{purpose}: {path} is empty or an unresolved Git LFS pointer')
    return path


def require_module(name, purpose):
    try:
        return importlib.import_module(name)
    except Exception as exc:
        raise DependencyError(f'{purpose}: package {name!r} unavailable ({type(exc).__name__}: {exc})') from exc


def git_commit(root):
    if os.environ.get('INTRO_AI_COMMIT_SHA'):
        return os.environ['INTRO_AI_COMMIT_SHA']
    try:
        sha = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain'], capture_output=True, text=True, timeout=120).stdout.strip()
        if sha:
            return sha + ('-dirty' if dirty else '')
    except Exception:
        pass
    return 'UNAVAILABLE (not a git checkout; set INTRO_AI_COMMIT_SHA)'


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return jsonable(value.to_dict('records'))
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (Path, datetime)):
        return str(value)
    return value


def first_existing(*candidates):
<<<<<<< Updated upstream
    return project_paths.unique_existing(candidates)
=======
    paths = [Path(c) for c in candidates if c]
    return next((p for p in paths if p.exists()), paths[-1])
>>>>>>> Stashed changes


class Analysis:
    """Per-notebook context: paths, provenance, non-destructive outputs, execution status and verification register."""

    def __init__(self, key, notebook):
        self.key, self.notebook = key, notebook
        self.root = project_root()
        self.outputs = self.root / 'outputs'
<<<<<<< Updated upstream
        self.analysis = project_paths.analysis_output(self.root)
=======
        self.analysis = Path(os.environ.get('INTRO_AI_ANALYSIS_OUTPUT_ROOT', self.outputs / 'analysis'))
>>>>>>> Stashed changes
        self.out = self.analysis / key
        self.dirs = {d: self.out / d for d in ('tables', 'figures', 'metrics', 'config', 'logs', 'checkpoints')}
        for directory in self.dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        data = self.root / 'Data'
<<<<<<< Updated upstream
        self.audio_roots = {0: project_paths.audio_root('MLAAD_BONA_FIDE_AUDIO_DIR'),
                            1: project_paths.audio_root('MLAAD_SYNTHETIC_AUDIO_DIR')}
=======
        self.audio_roots = {0: first_existing(os.environ.get('MLAAD_BONA_FIDE_AUDIO_DIR'), data / 'bona_fide', data / 'genuine_audio'),
                            1: first_existing(os.environ.get('MLAAD_SYNTHETIC_AUDIO_DIR'), data / 'MLAAD_10pct', data / 'MLAAD_10pct' / 'fake')}
>>>>>>> Stashed changes
        self.started = datetime.now(timezone.utc)
        self.stamp = self.started.strftime('%Y%m%dT%H%M%SZ')
        self.commit = git_commit(self.root)
        self.force = os.environ.get('INTRO_AI_FORCE_RERUN') == '1'
        self.strict = os.environ.get('INTRO_AI_STRICT') == '1'
        self.status, self.results, self.verification, self.written = {}, {}, {}, []
        print(f'{notebook} | root {self.root} | commit {self.commit} | outputs {self.out}')

    # -- inputs
    def upstream(self, notebook_key, relative, purpose):
        return require(self.analysis / notebook_key / relative, purpose)

    def get(self, key):
        if self.results.get(key) is None:
            raise DependencyError(f'investigation {key!r} has not executed in this session')
        return self.results[key]

    # -- outputs: write to a temporary file; archive a differing previous version instead of overwriting it
    def _publish(self, path, write, archive=True):
        temporary = path.with_name(f'.{path.name}.{self.stamp}.tmp')
        write(temporary)
        if path.exists() and sha256(path) == sha256(temporary):
            temporary.unlink()
            action = 'unchanged'
        else:
            action = 'created'
            if path.exists() and archive:
                backup = self.dirs['logs'] / 'superseded' / self.stamp / path.relative_to(self.out)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
                action = 'replaced (previous version archived)'
            os.replace(temporary, path)
        if archive:
            self.written.append({'path': str(path.relative_to(self.out)), 'action': action, 'sha256': sha256(path)})
        return path

    def table(self, frame, name, sub='tables'):
        return self._publish(self.dirs[sub] / name, lambda p: frame.to_csv(p, index=False))

    def save_json(self, payload, name, sub='metrics', archive=True):
        text = json.dumps(jsonable(payload), indent=2, sort_keys=True) + '\n'
        return self._publish(self.dirs[sub] / name, lambda p: p.write_text(text, encoding='utf-8'), archive)

    def figure(self, fig, stem):
        import matplotlib.pyplot as plt
        self._publish(self.dirs['figures'] / f'{stem}.png', lambda p: fig.savefig(p, format='png', dpi=300, bbox_inches='tight', metadata={'Software': None}))
        plt.show()
        plt.close(fig)

    def report(self, title, sections):
        """One Markdown report per notebook: execution status, key tables and the verification register."""
        lines = [f'# {title}', '', f'*{self.notebook} - run {self.stamp} - commit `{self.commit}`. '
                 'Automated summaries are not independently verified conclusions.*', '']
        sections = [('Execution status', pd.DataFrame([{'investigation': k, 'status': v['status'], 'reason': v['reason']} for k, v in self.status.items()])),
                    *sections, ('Human-verification items', pd.DataFrame(self.verification.values()))]
        for heading, body in sections:
            if isinstance(body, pd.DataFrame):
                try:
                    body = body.head(40).to_markdown(index=False)
                except ImportError:
                    body = '```\n' + body.head(40).to_string(index=False) + '\n```'
            lines += [f'## {heading}', '', str(body), '']
        return self._publish(self.dirs['tables'] / 'report.md', lambda p: p.write_text('\n'.join(lines), encoding='utf-8'))

    # -- execution
    def run(self, key, title, function, depends_on=()):
        """Run one investigation; record executed / pending_execution / failed so unrelated work continues."""
        started, record = time.time(), {'title': title, 'depends_on': list(depends_on)}
        try:
            missing = [d for d in depends_on if self.status.get(d, {}).get('status') != 'executed']
            if missing:
                raise DependencyError('upstream investigation(s) not executed: ' + ', '.join(missing))
            self.results[key] = function()
            record.update(status='executed', reason='')
        except DependencyError as exc:
            self.results[key] = None
            record.update(status='pending_execution', reason=str(exc))
        except Exception as exc:
            self.results[key] = None
            record.update(status='failed', reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-4000:])
            if self.strict:
                raise
        record['seconds'] = round(time.time() - started, 1)
        self.status[key] = record
        self.save_json({'notebook': self.notebook, 'commit': self.commit, 'run': self.stamp, 'investigations': self.status},
                       'execution_status.json', archive=False)
        print(f"[{record['status'].upper()}] {key}: {title} ({record['seconds']} s)" + (f" - {record['reason']}" if record['reason'] else ''))
        return self.results[key]

    def flag(self, item_id, topic, finding, evidence, alternatives, procedure, severity='high'):
        """Register an unresolved decision; automated interpretations are never marked as verified."""
        self.verification[item_id] = {'item_id': item_id, 'notebook': self.notebook, 'topic': topic, 'severity': severity,
                                      'automated_finding': finding, 'evidence': evidence, 'alternative_explanations': alternatives,
                                      'verification_procedure': procedure, 'status': 'unresolved', 'verified_by': ''}

    def resumable(self, name, records, compute, columns, token):
        """compute(record) -> dict for every record, appended to a checkpoint CSV so an interrupted run resumes."""
        path, meta = self.dirs['checkpoints'] / f'{name}.csv', self.dirs['checkpoints'] / f'{name}.json'
        token = fingerprint({'token': token, 'columns': list(columns)})
        if self.force or not meta.exists() or json.loads(meta.read_text()).get('token') != token:
            path.unlink(missing_ok=True)
            meta.write_text(json.dumps({'token': token}))
        header = ['recording_key', 'status', 'error', *columns]
        done = set(pd.read_csv(path, usecols=['recording_key'])['recording_key']) if path.exists() else set()
        todo = [r for r in records if r['recording_key'] not in done]
        print(f'{name}: {len(done)} rows reused, {len(todo)} to compute')
        buffer = []
        for i, record in enumerate(todo, 1):
            try:
                row = {'status': 'ok', 'error': '', **compute(record)}
            except Exception as exc:
                row = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            buffer.append({'recording_key': record['recording_key'], **row})
            if len(buffer) >= 200 or i == len(todo):
                pd.DataFrame(buffer).reindex(columns=header).to_csv(path, mode='a', header=not path.exists(), index=False)
                buffer = []
            if i % 1000 == 0:
                print(f'  {i}/{len(todo)}')
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=header)

    def finish(self, **configuration):
        self.table(pd.DataFrame(self.verification.values()), 'human_verification_register.csv')
        self.save_json({'notebook': self.notebook, 'commit': self.commit, 'started_utc': self.started, 'project_root': self.root,
                        'seed': SEED, 'bootstrap_replicates': BOOTSTRAP, 'confidence': CONFIDENCE, 'preprocessing': PREPROCESSING,
                        **configuration, 'execution_status': {k: v['status'] for k, v in self.status.items()},
                        'human_verification_items': len(self.verification), 'outputs_written': self.written}, 'run_configuration.json', 'config')
        summary = pd.DataFrame([{'investigation': k, **v} for k, v in self.status.items()])[['investigation', 'status', 'reason', 'seconds']]
        if (summary['status'] == 'failed').any():
            raise RuntimeError('investigation(s) failed; tracebacks are in metrics/execution_status.json')
        return summary


# --------------------------------------------------------------------------- recording identity, manifests and caches
def canonical_relative(value):
    parts = [p for p in str(value).strip().replace('\\', '/').split('/') if p not in ('', '.')]
    while len(parts) > 1 and parts[0].casefold() in ROOT_FOLDERS:  # storage-root folders changed between scans
        parts = parts[1:]
    return '/'.join(parts)


def with_keys(frame):
    """Add the class-aware recording key '<class_name>/<relative path without storage-root folders>'."""
    frame = frame.copy()
    if 'relative_path' not in frame and 'frozen_id' in frame:
        frame['relative_path'] = frame['frozen_id'].astype(str).str.split('/', n=1).str[1]
    labels = pd.to_numeric(frame['label'], errors='coerce')
    frame['recording_key'] = [f"{CLASS_NAMES.get(l, 'unknown')}/{canonical_relative(r)}" for l, r in zip(labels, frame['relative_path'])]
    return frame


def relative_id(path, outputs):
    return str(Path(path).relative_to(outputs)).replace('\\', '/')


def find_dirs(outputs, marker):
    """Directories under outputs/ (except outputs/analysis) containing a readable `marker` file."""
    return sorted({p.parent for p in Path(outputs).rglob(marker)
                   if relative_id(p, outputs).split('/')[0] != 'analysis' and not is_lfs_pointer(p)})


def load_manifests(outputs):
    """Every frozen manifest set, keyed by directory; identical sets share a content-hash partition_id."""
    sets = {}
    for directory in find_dirs(outputs, 'train_manifest.csv'):
        if not all((directory / f'{s}_manifest.csv').is_file() for s in SPLITS):
            continue
        frame = pd.concat([pd.read_csv(directory / f'{s}_manifest.csv', keep_default_na=False, dtype=str).assign(split=s) for s in SPLITS],
                          ignore_index=True)
        frame['label'] = pd.to_numeric(frame['label'], errors='raise').astype(int)
        frame = with_keys(frame)
        config = directory / 'split_config.json'
        frame['split_version'] = json.loads(config.read_text()).get('final_split_version', '') if config.is_file() else ''
        frame['partition_id'] = hashlib.sha256('\n'.join(sorted(frame['split'] + ':' + frame['recording_key'])).encode()).hexdigest()[:12]
        frame['manifest_sha256'] = frame['split'].map({s: sha256(directory / f'{s}_manifest.csv') for s in SPLITS})
        sets[relative_id(directory, outputs)] = frame
    if not sets:
        raise DependencyError(f'no complete train/validation/test manifest set under {outputs}')
    return sets


def reference_partition(manifests):
    """Model-agnostic reference: INTRO_AI_REFERENCE_PARTITION if set, else the partition shared by most manifest sets."""
    groups = {}
    for set_id, frame in manifests.items():
        groups.setdefault(frame['partition_id'].iat[0], []).append(set_id)
    chosen = os.environ.get('INTRO_AI_REFERENCE_PARTITION')
    if chosen:
        matches = [p for p, ids in groups.items() if chosen == p or any(chosen in (i, manifests[i]['split_version'].iat[0]) for i in ids)]
        if not matches:
            raise DependencyError(f'INTRO_AI_REFERENCE_PARTITION={chosen!r} matches no manifest set')
        pid = matches[0]
    else:  # most manifest sets, then most recordings, then a deterministic id order
        pid = max(groups, key=lambda p: (len(groups[p]), len(manifests[groups[p][0]]), p))
    return pid, groups[pid], manifests[groups[pid][0]]


def find_caches(outputs):
    caches, n = [], PREPROCESSING['n_mfcc']
    for directory in find_dirs(outputs, 'X_train.npy'):
        shape = np.load(directory / 'X_train.npy', mmap_mode='r').shape
        kind = ('vector' if len(shape) == 2 and shape[1] == 2 * n else 'coefficient_time' if len(shape) == 3 and shape[1] == n
                else 'time_coefficient' if len(shape) == 3 and shape[2] == n else 'other')
        caches.append({'cache_id': relative_id(directory, outputs), 'directory': directory, 'kind': kind, 'shape': shape})
    return caches


def cache_keys(directory, split):
    metadata = pd.read_csv(require(Path(directory) / f'{split}_metadata.csv', 'cache metadata'), keep_default_na=False, dtype=str)
    return with_keys(metadata)['recording_key'].tolist()


def corresponding_manifest(cache_dir, manifests, outputs):
    """The manifest set stored beside the cache's family folder (e.g. cnn/cnn/manifests for cnn/cnn/cache)."""
    for ancestor in (Path(cache_dir).parent, Path(cache_dir).parent.parent):
        set_id = relative_id(ancestor / 'manifests', outputs) if (ancestor / 'manifests').is_dir() else None
        if set_id in manifests:
            return set_id
    return None


def aligned(cache_dir, partition):
    """True when every cache split lists exactly the partition's recordings, in manifest order."""
    return all(cache_keys(cache_dir, s) == partition.loc[partition['split'] == s, 'recording_key'].tolist() for s in SPLITS)


def load_registry(ctx):
    """Canonical registry from Dataset_Integrity_Analysis, re-validated by SHA-256, indexed by recording key."""
    path = ctx.upstream('dataset_integrity', 'tables/canonical_recording_registry.csv', 'canonical registry (run Dataset_Integrity_Analysis first)')
    validation = json.loads(ctx.upstream('dataset_integrity', 'metrics/canonical_registry_validation.json', 'registry validation').read_text())
    if validation.get('registry_sha256') != sha256(path):
        raise DependencyError('the canonical registry changed after validation; re-run Dataset_Integrity_Analysis')
    registry = pd.read_csv(path, keep_default_na=False).replace('', np.nan)
    for column in ('label', 'native_sample_rate', 'channels', 'duration_seconds', 'file_size_mb', 'bytes_per_second', 'implied_bits_per_sample'):
        registry[column] = pd.to_numeric(registry[column], errors='coerce')
    registry['label'] = registry['label'].astype(int)
    # Cluster for dependence-aware resampling: bona fide source recording (speaker/session proxy); synthetic language x generator.
    registry['cluster_id'] = np.where(registry['label'] == 0, 'src:' + registry['source_recording_id'].astype(str),
                                      'gen:' + registry['language'].astype(str) + '/' + registry['tts_generator'].astype(str))
    return registry.set_index('recording_key', drop=False)


def standardised(X, axis):
    """Whether training features are already standardised along `axis` (per-feature mean ~0, SD ~1)."""
    sample = np.asarray(X[: min(len(X), 4000)], dtype=np.float64)
    reduce = tuple(a for a in range(sample.ndim) if a != axis)
    return bool(np.abs(sample.mean(axis=reduce)).max() < 0.05 and np.abs(sample.std(axis=reduce) - 1).max() < 0.05)


# --------------------------------------------------------------------------- audio pipeline (original settings)
def audio_available(roots):
    return all(r.is_dir() and next(r.rglob('*.wav'), None) is not None for r in roots.values())


def resolve_audio(row, roots):
    """Exactly one local file for a recording; ambiguity raises, absence returns None."""
    label, relative = int(row['label']), canonical_relative(row['relative_path'])
    candidates = [Path(str(row['path']))] if str(row.get('path', '')).strip() else []
    candidates += [roots[label] / relative, roots[label] / ('genuine_audio' if label == 0 else 'fake') / relative]
    found = {c.resolve() for c in candidates if c.is_file()}
    if len(found) > 1:
        raise ValueError(f"ambiguous audio for {row['recording_key']}")
    return found.pop() if found else None


def load_native(path):
    wave, rate = require_module('soundfile', 'audio decoding').read(str(path), dtype='float32', always_2d=True)
    return wave.mean(axis=1), int(rate)


def to_pipeline(wave, rate):
    """Original model input: resample (librosa default, as librosa.load), first 5 s, right zero-pad, peak-normalise."""
    sr, target = PREPROCESSING['sample_rate'], int(round(PREPROCESSING['sample_rate'] * PREPROCESSING['seconds']))
    if rate != sr:
        wave = require_module('librosa', 'resampling').resample(wave, orig_sr=rate, target_sr=sr)
    wave = np.pad(np.asarray(wave, dtype=np.float32)[:target], (0, max(0, target - len(wave))))
    peak = np.max(np.abs(wave))
    return wave / peak if peak > 0 else wave


def pooled_spectrum(audio, rate, length=2048):
    """Hann frames (2048, 50 % overlap, zero-padded edges), power pooled over frames (Dataset_Bandwidth_Audit estimator)."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(np.asarray(audio, np.float64), length // 2), length)[::length // 2]
    power = (np.abs(np.fft.rfft(frames * np.hanning(length + 1)[:-1], axis=1)) ** 2).sum(axis=0)
    power[1:-1] *= 2
    return np.fft.rfftfreq(length, 1 / rate), power


def band_fraction(audio, rate, cutoff=8000):
    bins, power = pooled_spectrum(audio, rate)
    return float(power[bins > cutoff].sum() / power.sum()) if power.sum() else np.nan


def rolloff(audio, rate, share):
    bins, power = pooled_spectrum(audio, rate)
    return float(bins[np.searchsorted(np.cumsum(power) / power.sum(), share)]) if power.sum() else np.nan


def mel_centres():
    return require_module('librosa', 'mel scale').mel_frequencies(n_mels=PREPROCESSING['n_mels'] + 2, fmax=PREPROCESSING['sample_rate'] / 2)[1:-1]


def highband_level(maps, centres, cutoff=8000):
    """Cepstrally smoothed level of mel bands above `cutoff` minus 1-4 kHz, from raw MFCC maps (n, coefficients, frames).

    librosa MFCCs are the orthonormal DCT-II of the dB mel spectrogram, so an inverse DCT of the kept coefficients
    (zero-padded to n_mels) reconstructs a smoothed log-mel envelope. Silent or padded frames (coefficients 2+ ~ 0) are excluded.
    """
    from scipy.fft import idct
    maps = np.asarray(maps, np.float64)
    padded = np.zeros((maps.shape[0], len(centres), maps.shape[2]))
    padded[:, :maps.shape[1]] = maps
    level = idct(padded, type=2, norm='ortho', axis=1)
    active = ~np.all(np.abs(maps[:, 1:]) < 1e-3, axis=1)
    high, low = level[:, centres > cutoff], level[:, (centres >= 1000) & (centres <= 4000)]
    out = np.full(len(maps), np.nan)
    for i in range(len(maps)):
        if active[i].sum() >= 3:
            out[i] = high[i][:, active[i]].mean() - low[i][:, active[i]].mean()
    return out, 1 - active.mean(axis=1)


# --------------------------------------------------------------------------- statistics
def wilson(k, n):
    return tuple(stats.binomtest(int(k), int(n)).proportion_ci(CONFIDENCE, method='wilson')) if n else (np.nan, np.nan)


def adjust(pvalues, method='fdr_bh'):
    """NaN-preserving multiplicity adjustment: Benjamini-Hochberg (SciPy) or any statsmodels method (e.g. 'holm')."""
    p = np.asarray(pvalues, dtype=float)
    out, ok = np.full_like(p, np.nan), np.isfinite(p)
    if ok.any():
        out[ok] = (stats.false_discovery_control(p[ok], method='bh') if method == 'fdr_bh' else
                   require_module('statsmodels.stats.multitest', 'multiplicity correction').multipletests(p[ok], method=method)[1])
    return out


def cramers_v(table):
    """Bias-corrected Cramer's V (Bergsma, 2013) after removing empty rows and columns."""
    t = np.asarray(table, dtype=float)
    t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
    n, (r, k) = t.sum(), t.shape
    if n <= 1 or min(r, k) < 2:
        return np.nan
    phi2 = max(0.0, stats.chi2_contingency(t, correction=False)[0] / n - (k - 1) * (r - 1) / (n - 1))
    denominator = min(k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)) - 1
    return float(np.sqrt(phi2 / denominator)) if denominator > 0 else np.nan


def mi_bits(x, y):
    """Plug-in mutual information in bits (scikit-learn) and the Miller-Madow bias-corrected value."""
    from sklearn.metrics import mutual_info_score
    table = pd.crosstab(pd.Series(x).astype(str).to_numpy(), pd.Series(y).astype(str).to_numpy()).to_numpy()
    mi = mutual_info_score(None, None, contingency=table) / math.log(2)
    correction = ((table > 0).sum() - table.shape[0] - table.shape[1] + 1) / (2 * table.sum() * math.log(2))
    return float(mi), float(max(0.0, mi - correction))


def delong(y, scores):
    """AUCs and covariance of correlated ROC curves (DeLong et al., 1988; fast algorithm of Sun & Xu, 2014)."""
    y, scores = np.asarray(y), np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    rank = lambda a: stats.rankdata(a, axis=1)  # mid-ranks
    tx, ty, tz = rank(pos), rank(neg), rank(np.hstack([pos, neg]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01, v10 = (tz[:, :m] - tx) / n, 1 - (tz[:, m:] - ty) / m
    return aucs, np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n


def auc_ci(y, score):
    auc, covariance = delong(y, np.asarray(score)[None, :])
    half = Z * math.sqrt(max(covariance[0, 0], 0))
    return float(auc[0]), (max(0.0, auc[0] - half), min(1.0, auc[0] + half))


def hedges_g(x1, x0):
    """Bias-corrected standardised mean difference (synthetic - bona fide) with a normal-approximation CI."""
    n1, n0 = len(x1), len(x0)
    pooled = math.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    if pooled == 0:
        return (math.copysign(np.inf, np.mean(x1) - np.mean(x0)) if np.mean(x1) != np.mean(x0) else 0.0, np.nan, np.nan)
    g = (1 - 3 / (4 * (n1 + n0) - 9)) * (np.mean(x1) - np.mean(x0)) / pooled
    se = math.sqrt((n1 + n0) / (n1 * n0) + g ** 2 / (2 * (n1 + n0)))
    return float(g), float(g - Z * se), float(g + Z * se)


def magnitude(effect):
    """Cohen (1988) conventions applied to |V|, |r| and Somers' D."""
    if not np.isfinite(effect):
        return 'undefined'
    effect = abs(effect)
    return 'negligible' if effect < 0.1 else 'small' if effect < 0.3 else 'medium' if effect < 0.5 else 'large'


def numeric_association(values, labels):
    """Numeric variable vs binary label: point-biserial r (CI), Spearman, Mann-Whitney, KS, AUC (DeLong CI), Hedges' g."""
    x = pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(float)
    y = np.asarray(labels, dtype=int)
    keep = np.isfinite(x)
    x, y = x[keep], y[keep]
    x1, x0 = x[y == 1], x[y == 0]
    out = {'kind': 'numeric', 'n': int(len(x)), 'n_missing': int((~keep).sum())}
    if min(len(x1), len(x0)) < 3:
        return {**out, 'note': 'insufficient non-missing data in one class'}
    out.update(mean_synthetic=x1.mean(), mean_bona_fide=x0.mean(), median_synthetic=np.median(x1), median_bona_fide=np.median(x0))
    if np.ptp(x) == 0:
        return {**out, 'note': 'constant variable: not testable'}
    separated = bool(x1.min() > x0.max() or x1.max() < x0.min())
    pearson, mw, ks = stats.pearsonr(x, y), stats.mannwhitneyu(x1, x0), stats.ks_2samp(x1, x0)
    rho = stats.spearmanr(x, y)
    auc, auc_interval = auc_ci(y, x)
    g = hedges_g(x1, x0)
    return {**out, 'pearson_r': pearson.statistic, 'pearson_ci95': tuple(pearson.confidence_interval(CONFIDENCE)), 'pearson_p': pearson.pvalue,
            'spearman_rho': rho.statistic, 'spearman_p': rho.pvalue, 'mannwhitney_p': mw.pvalue, 'ks_statistic': ks.statistic, 'ks_p': ks.pvalue,
            'auc_synthetic_higher': auc, 'auc_ci95': auc_interval, 'hedges_g': g[0], 'hedges_g_ci95': g[1:], 'perfect_separation': separated,
            'p_value': mw.pvalue, 'effect_size': abs(2 * auc - 1), 'effect_measure': "Somers' D = |2 AUC - 1|",
            'note': 'perfect class separation' if separated else ''}


def categorical_association(values, labels, permutations=200):
    """Categorical variable vs label: chi-square or Fisher exact, bias-corrected V (bootstrap CI), MI (permutation p), purity."""
    x = pd.factorize(pd.Series(values).astype(str))[0]
    y = np.asarray(labels, dtype=int)
    table = pd.crosstab(x, y)
    purity = table.max(axis=1) / table.sum(axis=1)
    out = {'kind': 'categorical', 'n': int(len(x)), 'levels': int(table.shape[0]),
           'share_in_single_class_levels': float(table.sum(axis=1)[purity == 1].sum() / len(x)),
           'perfect_separation': bool(table.shape[0] > 1 and (purity == 1).all())}
    if min(table.shape) < 2:
        return {**out, 'note': 'single level or single class: not testable'}
    chi2, p, dof, expected = stats.chi2_contingency(table)
    if table.shape == (2, 2):
        out['odds_ratio'], p = stats.fisher_exact(table)
    k = int(y.max()) + 1
    statistic = lambda a, b: cramers_v(np.bincount(a * k + b, minlength=(x.max() + 1) * k).reshape(-1, k))
    v_ci = stats.bootstrap((x, y), statistic, paired=True, vectorized=False, n_resamples=BOOTSTRAP, method='percentile',
                           random_state=SEED).confidence_interval
    mi, mi_corrected = mi_bits(x, y)
    from sklearn.metrics import mutual_info_score
    mi_p = stats.permutation_test((x, y), lambda a, b: mutual_info_score(a, b), permutation_type='pairings', vectorized=False,
                                  n_resamples=permutations, alternative='greater', random_state=SEED).pvalue
    return {**out, 'test': 'fisher_exact' if table.shape == (2, 2) else 'chi_square', 'chi2': chi2, 'dof': int(dof), 'p_value': float(p),
            'cramers_v': cramers_v(table), 'cramers_v_ci95': (v_ci.low, v_ci.high), 'mi_bits': mi, 'mi_bits_miller_madow': mi_corrected,
            'mi_permutation_p': mi_p, 'min_expected_count': float(expected.min()), 'expected_below_5_share': float((expected < 5).mean()),
            'effect_size': cramers_v(table), 'effect_measure': "bias-corrected Cramer's V",
            'note': 'perfect class separation' if out['perfect_separation'] else ''}


def conditional_mi(frame, target, variable, condition):
    """I(target; variable | condition) = sum_z p(z) I(target; variable | z); single-class strata contribute exactly 0."""
    strata = pd.DataFrame([{'stratum': z, 'n': len(g), 'both_classes': g[target].nunique() > 1,
                            'mi_bits': mi_bits(g[variable], g[target])[0] if g[target].nunique() > 1 and g[variable].nunique() > 1 else 0.0}
                           for z, g in frame.groupby(condition)])
    weights = strata['n'] / strata['n'].sum()
    return strata, float((weights * strata['mi_bits']).sum()), float(weights[strata['both_classes']].sum())


def cmh(tables):
    """Cochran-Mantel-Haenszel test and Mantel-Haenszel pooled odds ratio (statsmodels StratifiedTable)."""
    usable = [np.asarray(t, float) for t in tables if np.asarray(t).shape == (2, 2) and (np.asarray(t).sum(0) > 0).all() and (np.asarray(t).sum(1) > 0).all()]
    if len(usable) < 2:
        return {'usable_strata': len(usable), 'note': 'fewer than two strata with both classes and both levels (positivity violation)'}
    table = require_module('statsmodels.stats.contingency_tables', 'CMH test').StratifiedTable(usable)
    test = table.test_null_odds(correction=True)
    return {'usable_strata': len(usable), 'cmh_statistic': test.statistic, 'cmh_p': test.pvalue,
            'mh_odds_ratio': table.oddsratio_pooled, 'mh_odds_ratio_ci95': tuple(table.oddsratio_pooled_confint(alpha=1 - CONFIDENCE))}

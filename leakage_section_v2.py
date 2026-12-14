# Replacement for section 5 ("Duplicate and leakage analysis") of Dataset_Integrity_Analysis.ipynb.
# Paste the markdown cell over cell 10 and the code cell over cell 11. Everything else in the notebook stays as it is.
# It uses only names the notebook already defines (ctx, ac, OUT, np, pd, json, display) plus sklearn and scipy.

# %% [markdown]
# ## 5. Duplicate and leakage analysis
#
# **Hypothesis.** H0: no evaluation recording is identical or near-identical to a training recording, evaluation
# recordings do not score better because their source is also in training, every preprocessing statistic used by a
# final model was fitted on training data only, and the final test set was not used to make design decisions.
#
# **Method.**
# (a) *Identical audio*: equal file or decoded-content hashes (Section 3); coverage is reported because recordings
# that failed to decode have no hash.
# (b) *Near-duplicates*: nearest training neighbour in the shared 80-D MFCC summary, standardised with training
# statistics. The threshold is the 0.1st percentile of within-training nearest-neighbour distances **after removing
# exact (< 1e-6) training duplicates**, which otherwise drive it to 0. Each cross-split candidate gets automated
# evidence (decoded-audio hash equality, correlation of the full MFCC maps) and a suggested decision; the decision
# itself is read from `review/near_duplicate_review.csv`.
# (c) *Source overlap*: share of evaluation recordings whose source recording or work is in training (Wilson CIs);
# then an effect test: per class, accuracy on evaluation recordings with a seen source versus an unseen source
# (Fisher exact test, Benjamini-Hochberg), for a model-agnostic logistic-regression probe on the shared features
# and for every model prediction file found under `outputs/`. The stem-parsing rule is checked by hand in
# `review/source_id_review.csv`.
# (d) *Preprocessing*: every scaler outside `analysis/` and legacy folders is validated against its own training
# partition; failing scalers are traced to the notebooks that mention them, and whether a final model used each one
# is read from `review/scaler_usage.csv`.
# (e) *Pilot test exposure*: the pilot test set (a `*pilot*` folder under `outputs/`, or `INTRO_AI_PILOT_TEST_MANIFEST`)
# is cross-tabulated against every final split; decisions informed by pilot test results are read from
# `review/pilot_exposure_decisions.csv`; the unexposed final test recordings are exported for evaluation notebooks.
#
# **Review files.** Files under `outputs/analysis/dataset_integrity/review/` are written by a person, never by the
# notebook. Each run writes a pre-filled `*_template.csv` under `tables/`; copy it to `review/`, fill the decision
# columns and re-run this cell.
#
# **Interpretation.** Only identical audio, a reviewed duplicate, statistics fitted on evaluation data or a failing
# scaler used by a final model is *confirmed*. Generator overlap stays a design property of the stratified split.

# %%
import os
from pathlib import Path

REVIEW = ctx.out / 'review'  # human decisions; read here, never written
REVIEW.mkdir(parents=True, exist_ok=True)
LEGACY_PARTS = {'legacy', 'pilot_legacy', 'superseded'}
EXACT = 1e-6  # feature distance treated as an exact feature-level duplicate
NEAR_QUANTILE = 0.001  # fixed before looking at cross-split results
MAP_DUPLICATE, MAP_DISTINCT = 0.999, 0.95  # full-map correlation above / below which a decision is suggested
MIN_GROUP = 30  # smallest seen-source and unseen-source group for the effect test
MIN_GAP = 0.02  # accuracy advantage of seen sources treated as material
PILOT_ENV = 'INTRO_AI_PILOT_TEST_MANIFEST'


def is_legacy(path):
    """True for anything inside a legacy/, pilot_legacy/ or superseded/ folder below outputs/."""
    try:
        parts = Path(path).resolve().relative_to(OUT.resolve()).parts
    except ValueError:
        parts = Path(path).parts
    return bool(LEGACY_PARTS & {p.casefold() for p in parts})


def read_review(name, columns, template):
    """Write a pre-filled template under tables/ and return the human decision file under review/ (empty if absent)."""
    ctx.table(template, name.replace('.csv', '_template.csv'))
    path = REVIEW / name
    if not path.is_file():
        return pd.DataFrame(columns=columns), False
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    return frame, True


def decision(series):
    return series.fillna('').astype(str).str.strip().str.lower()


# ---------------------------------------------------------------------------------------------- (a) identical audio
def identical_audio(frame):
    acoustics = ctx.results.get('3_acoustics')
    if acoustics is None:
        return pd.DataFrame(), 'unverified (audio pending)'
    table = acoustics['table'].merge(frame[['recording_key', 'split', 'class_name']], on='recording_key')
    rows = []
    for column in ('file_sha256', 'pcm16_sha256'):
        for _, group in table[table[column].notna() & table[column].duplicated(keep=False)].groupby(column):
            rows.append({'type': column, 'n': len(group), 'splits': ','.join(sorted(group['split'].unique())),
                         'crosses_splits': group['split'].nunique() > 1, 'crosses_classes': group['class_name'].nunique() > 1,
                         'recording_keys': '; '.join(group['recording_key'])})
    duplicates = pd.DataFrame(rows, columns=['type', 'n', 'splits', 'crosses_splits', 'crosses_classes', 'recording_keys'])
    hashed, total = int(table['pcm16_sha256'].notna().sum()), len(frame)
    coverage = f'hashes for {hashed:,} of {total:,} recordings'
    if duplicates['crosses_splits'].any():
        groups = duplicates.loc[duplicates['crosses_splits'], 'recording_keys'].nunique()  # same group can match on both hashes
        return duplicates, f'confirmed leakage ({groups} cross-split group(s) of identical audio; {coverage})'
    return duplicates, ('no evidence' if hashed == total else f'no evidence among hashed audio ({coverage})')


# ---------------------------------------------------------------------------------------------- (b) near-duplicates
def audio_evidence(pairs):
    acoustics = ctx.results.get('3_acoustics')
    pairs = pairs.assign(same_file=None, same_pcm16=None)
    if acoustics is None or pairs.empty:
        return pairs
    table = acoustics['table'].drop_duplicates('recording_key').set_index('recording_key')
    for column, out in (('file_sha256', 'same_file'), ('pcm16_sha256', 'same_pcm16')):
        a, b = pairs['recording_key'].map(table[column]), pairs['nearest_train_key'].map(table[column])
        pairs[out] = [bool(x == y) if pd.notna(x) and pd.notna(y) else None for x, y in zip(a, b)]
    return pairs


def map_evidence(pairs, cache_id):
    """Correlation and largest difference between the two recordings' full (normalised) MFCC maps."""
    pairs = pairs.assign(map_correlation=np.nan, map_max_abs_difference=np.nan)
    cache = next((c for c in ac.find_caches(OUT) if c['cache_id'] == cache_id and c['kind'] in ('coefficient_time', 'time_coefficient')), None)
    if cache is None or pairs.empty:
        return pairs
    arrays = {s: np.load(cache['directory'] / f'X_{s}.npy', mmap_mode='r') for s in ac.SPLITS}
    where = {k: (s, i) for s in ac.SPLITS for i, k in enumerate(ac.cache_keys(cache['directory'], s))}
    for row in pairs.itertuples():
        if row.recording_key in where and row.nearest_train_key in where:
            a, b = (np.asarray(arrays[where[k][0]][where[k][1]], np.float64).ravel() for k in (row.recording_key, row.nearest_train_key))
            pairs.at[row.Index, 'map_correlation'] = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else np.nan
            pairs.at[row.Index, 'map_max_abs_difference'] = float(np.abs(a - b).max())
    return pairs


def near_duplicates():
    features = ctx.results.get('4_shared_features')
    if features is None:
        return {'label': 'unverified (features pending)', 'summary': pd.DataFrame(), 'pairs': pd.DataFrame(), 'within_train_exact': 0}
    neighbors = ac.require_module('sklearn.neighbors', 'near-duplicate search')
    data = features['data']
    keys, split = data['keys'].astype(str), data['split'].astype(str)
    train = split == 'train'
    mean, sd = data['summary'][train].mean(0), data['summary'][train].std(0)
    Z = (data['summary'] - mean) / np.where(sd > 0, sd, 1)
    distance, nearest = neighbors.NearestNeighbors(n_neighbors=2).fit(Z[train]).kneighbors(Z)
    own = train.astype(int)  # a training recording's first neighbour is itself
    distance, nearest = distance[np.arange(len(Z)), own], nearest[np.arange(len(Z)), own]
    within = distance[train]
    positive = within[within >= EXACT]
    threshold = float(np.quantile(positive, NEAR_QUANTILE)) if len(positive) else EXACT
    near = pd.DataFrame({'split': split, 'recording_key': keys, 'nearest_train_key': keys[train][nearest], 'distance': distance})
    near['exact_features'] = near['distance'] < EXACT
    near['candidate'] = near['distance'] <= threshold
    near['cross_class'] = near['recording_key'].str.split('/').str[0] != near['nearest_train_key'].str.split('/').str[0]
    summary = (near.groupby('split').agg(n=('distance', 'size'), candidates=('candidate', 'sum'), exact=('exact_features', 'sum'),
                                         median_distance=('distance', 'median')).reset_index().assign(threshold=threshold))
    pairs = near[near['candidate'] & (near['split'] != 'train')].reset_index(drop=True)
    pairs = map_evidence(audio_evidence(pairs), features['source'])
    corr = pairs['map_correlation']
    pairs['suggested_decision'] = np.select([pairs['same_pcm16'].eq(True), corr >= MAP_DUPLICATE, corr < MAP_DISTINCT],
                                            ['duplicate', 'duplicate', 'distinct'], 'listen')
    columns = ['recording_key', 'nearest_train_key', 'decision', 'reviewer', 'note']
    template = pairs[['recording_key', 'nearest_train_key', 'split', 'distance', 'cross_class', 'same_pcm16', 'map_correlation',
                      'suggested_decision']].assign(decision='', reviewer='', note='')
    review, _ = read_review('near_duplicate_review.csv', columns, template)
    review = review[decision(review['decision']).isin(['duplicate', 'distinct'])].drop_duplicates(['recording_key', 'nearest_train_key'], keep='last')
    pairs = pairs.merge(review[['recording_key', 'nearest_train_key', 'decision', 'reviewer']], on=['recording_key', 'nearest_train_key'], how='left')
    confirmed = pairs['same_pcm16'].eq(True) | decision(pairs['decision']).eq('duplicate')
    cleared = decision(pairs['decision']).eq('distinct') & ~confirmed
    n = len(pairs)
    if n == 0:
        label = 'no evidence (no cross-split candidates)'
    elif confirmed.any():
        label = f'confirmed leakage ({int(confirmed.sum())} of {n} pairs are the same recording)'
    elif cleared.all():
        label = f'no evidence ({n} candidates reviewed as distinct)'
    else:
        label = f'potential leakage - unverified ({int(cleared.sum())} of {n} candidates reviewed)'
    return {'label': label, 'summary': summary, 'pairs': pairs, 'within_train_exact': int(near.loc[train, 'exact_features'].sum())}


# ---------------------------------------------------------------------------------------------- (c) source overlap
SOURCE_COLUMNS = ('source_recording_id', 'source_work_id')
SCORE_COLUMNS = ('y_pred', 'prediction', 'predicted_label', 'pred', 'y_score', 'score', 'probability', 'prob_synthetic', 'y_prob')


def evaluators(frame):
    """(name, recording_key, true label, predicted label) for the shared-feature probe and every model prediction file."""
    features = ctx.results.get('4_shared_features')
    if features is not None:
        linear = ac.require_module('sklearn.linear_model', 'source-overlap probe')
        data = features['data']
        keys, split = data['keys'].astype(str), data['split'].astype(str)
        labels = pd.Series(keys).map(frame.set_index('recording_key')['label']).to_numpy()
        train = split == 'train'
        mean, sd = data['summary'][train].mean(0), data['summary'][train].std(0)
        Z = (data['summary'] - mean) / np.where(sd > 0, sd, 1)
        probe = linear.LogisticRegression(max_iter=5000, class_weight='balanced', random_state=ac.SEED).fit(Z[train], labels[train].astype(int))
        yield 'probe: logistic regression on shared MFCC summary', keys[~train], labels[~train].astype(int), probe.predict(Z[~train])
    for path in sorted(OUT.rglob('*prediction*.csv')):
        name = ac.relative_id(path, OUT)
        if name.startswith('analysis/') or is_legacy(path) or ac.is_lfs_pointer(path):
            continue
        try:
            columns = set(pd.read_csv(path, nrows=0).columns)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        score = next((c for c in SCORE_COLUMNS if c in columns), None)
        if not ({'relative_path', 'label'} <= columns and score):
            continue
        table = ac.with_keys(pd.read_csv(path, keep_default_na=False, dtype=str))
        values = pd.to_numeric(table[score], errors='coerce')
        predicted = values if set(values.dropna().unique()) <= {0, 1} else (values >= 0.5).astype(float)
        keep = values.notna().to_numpy()
        yield name, table['recording_key'].to_numpy()[keep], pd.to_numeric(table['label']).to_numpy()[keep].astype(int), predicted.to_numpy()[keep].astype(int)


def source_effect(frame):
    fisher = ac.require_module('scipy.stats', 'Fisher exact test').fisher_exact
    seen = {c: set(frame.loc[frame['split'] == 'train', c]) for c in SOURCE_COLUMNS}
    identifiers = frame.set_index('recording_key')[[*SOURCE_COLUMNS, 'split']]
    rows = []
    for name, keys, y, predicted in evaluators(frame):
        ids = identifiers.reindex(keys)
        evaluation = (ids['split'].notna() & (ids['split'] != 'train')).to_numpy()  # reference evaluation recordings only
        correct = predicted == y
        for column in SOURCE_COLUMNS:
            in_train = ids[column].isin(seen[column]).to_numpy()
            for label, cls in ac.CLASS_NAMES.items():
                s, u = evaluation & (y == label) & in_train, evaluation & (y == label) & ~in_train
                k_s, n_s, k_u, n_u = int(correct[s].sum()), int(s.sum()), int(correct[u].sum()), int(u.sum())
                testable = n_s >= MIN_GROUP and n_u >= MIN_GROUP
                p = fisher([[k_s, n_s - k_s], [k_u, n_u - k_u]], alternative='greater')[1] if testable else np.nan
                rows.append({'evaluator': name, 'identifier': column, 'class_name': cls, 'n_seen_source': n_s, 'n_unseen_source': n_u,
                             'accuracy_seen': k_s / n_s if n_s else np.nan, 'accuracy_unseen': k_u / n_u if n_u else np.nan,
                             'accuracy_seen_ci95': ac.wilson(k_s, n_s), 'accuracy_unseen_ci95': ac.wilson(k_u, n_u),
                             'testable': testable, 'p_value': p})
    effect = pd.DataFrame(rows)
    if len(effect):
        effect['advantage_seen'] = effect['accuracy_seen'] - effect['accuracy_unseen']
        effect['p_value_bh'] = ac.adjust(effect['p_value'])
    return effect


def source_overlap(frame):
    overlap = []
    for column, subset in (('source_recording_id', frame), ('source_work_id', frame), ('language_generator', frame[frame['label'] == 1])):
        seen = set(subset.loc[subset['split'] == 'train', column])
        for (split, cls), group in subset[subset['split'] != 'train'].groupby(['split', 'class_name']):
            k = int(group[column].isin(seen).sum())
            overlap.append({'identifier': column, 'split': split, 'class_name': cls, 'n': len(group), 'shared_with_train': k,
                            'share': k / len(group), 'share_ci95': ac.wilson(k, len(group))})
    overlap = pd.DataFrame(overlap)
    effect = source_effect(frame)
    sample = pd.concat([g.sample(min(len(g), 20), random_state=ac.SEED) for _, g in frame.groupby('class_name')])
    template = sample[['recording_key', 'utterance_stem', 'source_recording_id', 'source_work_id']].assign(correct='', reviewer='', note='')
    review, found = read_review('source_id_review.csv', ['recording_key', 'correct'], template)
    answers = decision(review['correct'])
    rule = ('source-id rule not yet checked' if not found or not answers.isin(['yes', 'no']).any()
            else f'source-id rule wrong for {int(answers.eq("no").sum())} of {int(answers.isin(["yes", "no"]).sum())} checked'
            if answers.eq('no').any() else f'source-id rule confirmed on {int(answers.eq("yes").sum())} recordings')
    shared = int(overlap.loc[overlap['identifier'].isin(SOURCE_COLUMNS), 'shared_with_train'].sum())
    testable = effect[effect['testable']] if len(effect) else effect
    if shared == 0:
        label = 'no evidence (no source shared with training)'
    elif testable.empty:
        label = 'potential leakage - unverified (too few seen- or unseen-source recordings to test)'
    elif ((testable['p_value_bh'] < 0.05) & (testable['advantage_seen'] > MIN_GAP)).any():
        label = 'potential leakage - seen sources score higher (tables/source_overlap_effect.csv)'
    else:
        label = 'overlap present; no measurable advantage for seen sources'
    return {'label': f'{label}; {rule}', 'overlap': overlap, 'effect': effect}


# ---------------------------------------------------------------------------------------------- (d) preprocessing
def notebooks_mentioning(names):
    """Notebook (.ipynb) paths under the project root, outside Data/ and outputs/, whose text mentions each file name."""
    texts = []
    for directory, folders, files in os.walk(ctx.root):
        folders[:] = [f for f in folders if f not in ('Data', 'outputs', '.git', '.ipynb_checkpoints')]
        for file in files:
            if file.endswith('.ipynb'):
                path = Path(directory) / file
                try:
                    texts.append((ac.relative_id(path, ctx.root), path.read_text(encoding='utf-8', errors='ignore')))
                except OSError:
                    continue
    return {n: '; '.join(p for p, t in texts if n in t) for n in names}


def preprocessing_checks(population):
    """Each scaler vs its own training partition; cache standardisation; class weights vs training labels."""
    joblib = ac.require_module('joblib', 'scaler validation')
    manifests, reference, rows = population['manifests'], population['reference'], []
    data = (ctx.results.get('4_shared_features') or {}).get('data')
    raw = data['summary'][data['split'] == 'train'] if data is not None else None
    for path in sorted(p for p in OUT.rglob('*scaler*.joblib') if not ac.relative_id(p, OUT).startswith('analysis/') and not is_legacy(p)):
        set_id = ac.corresponding_manifest(path.parent, manifests, OUT)
        partition = manifests[set_id] if set_id else reference
        scaler = joblib.load(path)
        row = {'artifact': ac.relative_id(path, OUT), 'partition': set_id or 'reference (no manifest beside this folder)',
               'n_samples_seen': int(np.max(scaler.n_samples_seen_)), 'n_train': int((partition['split'] == 'train').sum())}
        row['passed'] = row['n_samples_seen'] == row['n_train']
        if raw is not None and partition['partition_id'].iat[0] == population['pid'] and scaler.mean_.shape == raw.shape[1:]:
            mean_gap = np.abs(scaler.mean_ - raw.mean(0)) / raw.std(0)
            scale_gap = np.abs(scaler.scale_ / raw.std(0) - 1)
            row.update(max_relative_mean_difference=float(mean_gap.max()), max_relative_scale_difference=float(scale_gap.max()),
                       worst_feature=int(np.argmax(np.maximum(mean_gap, scale_gap))), features_off=int(((mean_gap >= 1e-3) | (scale_gap >= 1e-3)).sum()))
            row['passed'] = row['passed'] and row['max_relative_mean_difference'] < 1e-3 and row['max_relative_scale_difference'] < 1e-3
        rows.append({'check': 'scaler fitted on its training partition', **row})
    for cache in ac.find_caches(OUT):
        if is_legacy(cache['directory']):
            continue
        axis = 2 if cache['kind'] == 'time_coefficient' else 1
        X = {s: np.load(cache['directory'] / f'X_{s}.npy', mmap_mode='r') for s in ac.SPLITS}
        evaluation_exact = [s for s in ('validation', 'test') if ac.standardised(X[s], axis) and
                            np.abs(np.asarray(X[s][:2000], np.float64).mean(axis=tuple(a for a in range(X[s].ndim) if a != axis))).max() < 1e-6]
        rows.append({'check': 'cache standardised on training data only', 'artifact': cache['cache_id'], 'passed': not evaluation_exact,
                     'detail': f'train standardised: {ac.standardised(X["train"], axis)}; evaluation splits exactly standardised: {evaluation_exact}'})
        weights = next((p for p in (cache['directory'] / 'class_weights.json', cache['directory'].parent / 'configs' / 'class_weights.json') if p.is_file()), None)
        if weights:
            y = np.load(cache['directory'] / 'y_train.npy')
            expected = {str(c): len(y) / (2 * int((y == c).sum())) for c in (0, 1)}
            stored = json.loads(weights.read_text()).get('class_weights', {})
            rows.append({'check': 'class weights balanced on training labels', 'artifact': ac.relative_id(weights, OUT),
                         'passed': all(abs(float(stored.get(k, np.nan)) - v) < 1e-6 for k, v in expected.items()), 'detail': f'stored {stored}, expected {expected}'})
    checks = pd.DataFrame(rows, columns=['check', 'artifact', 'passed']) if not rows else pd.DataFrame(rows)
    failed = checks[~checks['passed'].astype(bool)]
    names = [Path(a).name for a in failed['artifact']]
    mentions = notebooks_mentioning(names) if names else {}
    checks['mentioned_in'] = checks['artifact'].map(lambda a: mentions.get(Path(a).name, ''))
    return checks


def preprocessing(population):
    checks = preprocessing_checks(population)
    failed = checks[~checks['passed'].astype(bool)]
    scalers = failed[failed['check'] == 'scaler fitted on its training partition']
    template = scalers[['artifact', 'mentioned_in']].assign(used_by_final_model='', model='', evidence='')
    review, _ = read_review('scaler_usage.csv', ['artifact', 'used_by_final_model', 'evidence'], template)
    usage = dict(zip(review['artifact'], decision(review['used_by_final_model'])))
    used = [a for a in scalers['artifact'] if usage.get(a) == 'yes']
    untraced = [a for a in scalers['artifact'] if usage.get(a) not in ('yes', 'no')]
    total = int((checks['check'] == 'scaler fitted on its training partition').sum())
    if (failed['check'] == 'cache standardised on training data only').any():
        label = 'confirmed leakage (a cache was standardised on evaluation data)'
    elif used:
        label = f'confirmed: final model(s) used {len(used)} scaler(s) that do not match their training data - refit and retrain'
    elif untraced:
        label = f'potential leakage or stale artifact - unverified ({len(untraced)} of {len(scalers)} failing scalers not traced)'
    elif len(scalers):
        label = f'no evidence: {len(scalers)} failing scaler(s) unused by any final model - move them to a legacy/ folder ({total - len(scalers)} of {total} pass)'
    elif (failed['check'] == 'class weights balanced on training labels').any():
        label = 'potential leakage - class weights do not match training labels'
    else:
        label = f'no evidence (all {total} scalers and every cache check pass)'
    return {'label': label, 'checks': checks, 'used': used, 'untraced': untraced}


# ---------------------------------------------------------------------------------------------- (e) pilot test exposure
def pilot_test_keys():
    """Recording keys of the pilot test set: INTRO_AI_PILOT_TEST_MANIFEST (file or folder), else *pilot* folders under outputs/."""
    chosen = os.environ.get(PILOT_ENV)
    if chosen:
        roots, origin = [Path(chosen)], PILOT_ENV
    else:
        roots, origin = [d for d in OUT.rglob('*pilot*') if d.is_dir() and not ac.relative_id(d, OUT).startswith('analysis/')], 'outputs/*pilot*'
    files = [r for r in roots if r.is_file()] + [p for r in roots if r.is_dir() for p in sorted(r.rglob('*.csv'))]
    keys, sources = set(), []
    for path in files:
        if ac.is_lfs_pointer(path):
            continue
        try:
            table = pd.read_csv(path, keep_default_na=False, dtype=str)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        if not {'relative_path', 'label'} <= set(table.columns):
            continue
        if 'split' in table.columns:
            table = table[table['split'].str.lower() == 'test']
        elif 'test' not in path.name.lower():
            continue
        if len(table):
            keys |= set(ac.with_keys(table)['recording_key'])
            sources.append(str(path))
    return keys, sources, origin


def pilot_exposure(population):
    configs = []
    for path in sorted(OUT.rglob('split_config.json')):
        if ac.relative_id(path, OUT).startswith('analysis/') or ac.is_lfs_pointer(path):
            continue
        config = json.loads(path.read_text())
        configs.append({'config': ac.relative_id(path, OUT), 'creation_method': str(config.get('creation_method', '')),
                        'final_split_version': config.get('final_split_version', ''), 'group_key': config.get('group_key_used_or_null')})
    configs = pd.DataFrame(configs, columns=['config', 'creation_method', 'final_split_version', 'group_key'])
    mentioned = configs['creation_method'].str.contains('pilot', case=False).any()
    keys, sources, origin = pilot_test_keys()
    crosstab = pd.DataFrame([{'manifest_set': set_id, 'split': split, 'n': int((frame['split'] == split).sum()),
                              'in_pilot_test': int(frame.loc[frame['split'] == split, 'recording_key'].isin(keys).sum())}
                             for set_id, frame in population['manifests'].items() for split in ac.SPLITS])
    reference = population['reference']
    final_test = reference.loc[reference['split'] == 'test', 'recording_key']
    exposed = final_test.isin(keys)
    unexposed = pd.DataFrame({'recording_key': final_test[~exposed]})
    template = pd.DataFrame({'decision': ['', ''], 'informed_by': ['pilot_test | validation | none', ''], 'models_affected': '', 'evidence': ''})
    review, found = read_review('pilot_exposure_decisions.csv', ['decision', 'informed_by'], template)
    informed = decision(review['informed_by'])
    from_pilot = int(informed.eq('pilot_test').sum())
    n_test, n_exposed = len(final_test), int(exposed.sum())
    if not mentioned and not keys:
        label = 'no evidence (no pilot split recorded)'
    elif not keys:
        label = f'documented methodological risk - pilot test set not found, exposure unquantified (set {PILOT_ENV})'
    elif not found or not informed.isin(['pilot_test', 'validation', 'none']).any():
        label = f'documented methodological risk - {n_exposed} of {n_test} final test recordings were pilot test; decision log not filled'
    elif from_pilot:
        label = (f'documented methodological risk - {from_pilot} decision(s) used pilot test results; report test metrics on the '
                 f'{n_test - n_exposed} unexposed recordings (tables/pilot_unexposed_test_keys.csv)')
    else:
        label = f'bounded - {n_exposed} of {n_test} final test recordings were pilot test, and no logged decision used pilot test results'
    return {'label': label, 'configs': configs, 'crosstab': crosstab, 'unexposed': unexposed, 'sources': sources, 'origin': origin}


# ---------------------------------------------------------------------------------------------- assembly
def investigate_leakage():
    population, frame = ctx.get('1_population'), ctx.get('2_metadata')['frame']
    frame = frame.assign(language_generator=frame['language'] + '/' + frame['tts_generator'])
    duplicates, identical_label = identical_audio(frame)
    near = near_duplicates()
    source = source_overlap(frame)
    stems = frame.groupby('utterance_stem').agg(classes=('class_name', 'nunique'), splits=('split', lambda s: ','.join(sorted(set(s)))))
    shared = stems[stems['classes'] > 1].reset_index()
    prep = preprocessing(population)
    pilot = pilot_exposure(population)
    for table, name in ((duplicates, 'duplicate_audio_groups.csv'), (near['pairs'], 'near_duplicate_candidates.csv'),
                        (near['summary'], 'near_duplicate_summary.csv'), (source['overlap'], 'overlap_across_splits.csv'),
                        (source['effect'], 'source_overlap_effect.csv'), (shared, 'shared_utterance_stems.csv'),
                        (prep['checks'], 'preprocessing_checks.csv'), (pilot['configs'], 'split_configs.csv'),
                        (pilot['crosstab'], 'pilot_test_exposure.csv'), (pilot['unexposed'], 'pilot_unexposed_test_keys.csv')):
        ctx.table(table, name)
    classification = pd.DataFrame([
        {'finding': 'identical audio across partitions', 'classification': identical_label},
        {'finding': 'feature-level near-duplicates across partitions', 'classification': near['label']},
        {'finding': 'source / speaker-proxy overlap', 'classification': source['label']},
        {'finding': 'TTS-generator overlap', 'classification': 'legitimate subgroup overlap (no unseen-generator evaluation possible)'},
        {'finding': 'shared source utterances across classes', 'classification': f'legitimate by design ({len(shared)} stems)'},
        {'finding': 'preprocessing fitted outside its training partition', 'classification': prep['label']},
        {'finding': 'pilot test-set exposure before the final split', 'classification': pilot['label']}])
    ctx.table(classification, 'leakage_classification.csv')
    open_items = classification[classification['classification'].str.contains(
        'unverified|risk|not yet|not filled|not found|wrong|confirmed leakage|confirmed:|seen sources score higher', case=False)]
    ctx.flag('DI-LEAK', 'Leakage classification', f'{len(open_items)} finding(s) still need a decision: ' + '; '.join(open_items['finding']),
             'tables/leakage_classification.csv and the *_template.csv tables',
             'Identifiers and thresholds are heuristic; summary features can coincide for different audio.',
             f'Copy each *_template.csv from tables/ to {REVIEW}, fill the decision columns, re-run section 5.')
    if prep['untraced'] or prep['used']:
        ctx.flag('DI-PREPROCESSING', 'Scalers that do not match their training data', '; '.join(prep['used'] + prep['untraced']),
                 'tables/preprocessing_checks.csv (worst_feature, features_off, mentioned_in)',
                 'Stale artifacts from a pilot split or an earlier feature definition left beside final ones.',
                 'Record in review/scaler_usage.csv which scaler each final model loaded; move unused ones to a legacy/ folder.')
    if len(near['summary']):
        print(f"Near-duplicate threshold {near['summary']['threshold'].iat[0]:.4g} (exact training duplicates excluded); "
              f"{near['within_train_exact']} exact feature duplicates within training.")
    print(f"Pilot test sources ({pilot['origin']}): {pilot['sources'] or 'none found'}")
    return {'classification': classification, 'near_summary': near['summary'], 'near_pairs': near['pairs'], 'overlap': source['overlap'],
            'effect': source['effect'], 'checks': prep['checks'], 'pilot': pilot['crosstab']}


leakage = ctx.run('5_leakage', 'Duplicate and leakage analysis', investigate_leakage, depends_on=('2_metadata',))
if leakage:
    with pd.option_context('display.max_colwidth', 160):
        display(leakage['classification'], leakage['near_summary'], leakage['near_pairs'], leakage['effect'], leakage['checks'], leakage['pilot'])

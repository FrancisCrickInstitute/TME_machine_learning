"""
Shared code for the patient-level recurrence models.

The ECM model (ecm_patient_model_fitting) and the PSA + T-stage model
(psa_tstage_model_fitting) use the same nested cross-validation:

    - the same outer and inner patient folds as the tile-level
      recurrence models (tile_model_fitting);
    - the same logistic-regression hyperparameter grid, one generated
      script per outer fold and grid point;
    - the same inner-CV evaluation over tile-count thresholds and
      classification probability thresholds;
    - the same selection rules, using inner-CV results only, and the
      same outer-test evaluation and patient-probability output.

This module holds those shared parts. Each model module adds its own
patient features, paths and pipeline stages.
"""

import ast
import os
import sys

import numpy as np
import pandas as pd
from glob import glob

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


# ================================================================
# TILE MODULE
# ================================================================

# tile_model_fitting.py lives in the sibling tile_classification_models
# folder of this repository.

PATIENT_MODULE_DIR = os.path.dirname(
    os.path.abspath(__file__)
).replace(os.sep, '/')

TILE_MODULE_DIR = os.path.join(
    os.path.dirname(PATIENT_MODULE_DIR),
    'tile_classification_models'
).replace(os.sep, '/')

if TILE_MODULE_DIR not in sys.path:
    sys.path.insert(0, TILE_MODULE_DIR)

import tile_model_fitting as tmf  # noqa: E402  (needs sys.path above)


# ================================================================
# SETTINGS
# ================================================================

# Tile-count thresholds: test patients with fewer tiles are excluded
# when evaluating a patient-level model.
TILE_COUNT_THRESHOLDS = [0, 2, 5, 10, 15, 20, 25, 30, 35]

N_INNER_FOLDS = 5

# Inner-CV results with fewer test patients than this are skipped.
MIN_TEST_PATIENTS = 5

# Logistic-regression hyperparameter grid.
LOGISTIC_PENALTIES = ['l1', 'l2', 'elasticnet']
LOGISTIC_CS = [10**x for x in range(-4, 5)]
LOGISTIC_L1_RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]


# ================================================================
# PATHS
# ================================================================

# Patient-level code and outputs sit next to the tile-level ones:
#   <...>/model_evaluation/patient_level/<task>/shuffle_NNN/
#   <FEATURE_DIR>/patient_level/<task>/shuffle_NNN/

PATIENT_CODE_PARENT_DIR = (
    os.path.dirname(tmf.CODE_PARENT_DIR.rstrip('/'))
    + '/patient_level/'
)

PATIENT_FEATURE_DIR = tmf.FEATURE_DIR + 'patient_level/'


def logistic_run_name(outer_fold, run_id):
    """Run name used in the logistic run key."""

    return f'Fold_{outer_fold:05d}_Run_{run_id:05d}'


# ================================================================
# LOGISTIC RUN KEY AND MODEL
# ================================================================

def load_logistic_run_key(run_key_path):
    """
    Load the logistic-regression run key written by
    write_logistic_run_scripts().

    Returns:
        df_logistic: One row per run with columns run_name, fold,
            penalty, C (float), solver and l1_ratio (float, or None
            for l1/l2 penalties).
    """

    df_logistic = pd.read_csv(
        run_key_path,
        sep=r'\s+',
        header=None,
        names=['run_name', 'fold', 'penalty', 'C', 'solver', 'l1_ratio'],
        dtype=str,
        keep_default_na=False
    )

    df_logistic['fold'] = df_logistic['fold'].astype(int)
    df_logistic['C'] = df_logistic['C'].astype(float)
    # Object dtype keeps None (rather than NaN) for l1/l2 penalties.
    df_logistic['l1_ratio'] = pd.Series(
        [
            None if value == 'None' else float(value)
            for value in df_logistic['l1_ratio']
        ],
        index=df_logistic.index,
        dtype=object
    )

    if df_logistic['run_name'].duplicated().any():
        raise ValueError(
            f'Duplicate run names in {run_key_path}. Re-run '
            'write_logistic_run_scripts(), which rewrites the run key.'
        )

    return df_logistic


def create_logistic_model(run_params):
    """
    Create an unfitted logistic regression model from one row of
    the logistic run key (a Series, or a one-row DataFrame).
    """

    if isinstance(run_params, pd.DataFrame):
        run_params = run_params.iloc[0]

    l1_ratio = run_params['l1_ratio']

    if l1_ratio is None or pd.isna(l1_ratio):
        l1_ratio = None

    return LogisticRegression(
        penalty=run_params['penalty'],
        C=float(run_params['C']),
        solver=run_params['solver'],
        l1_ratio=l1_ratio,
        max_iter=1000,
        random_state=8,
    )


# ================================================================
# OUTER AND INNER FOLDS
# ================================================================

def split_outer_fold(
    df_tiles,
    shuffle,
    outer_fold
):
    """
    Split the recurrence tiles into outer-training and outer-test
    tiles, exactly as the tile-level recurrence pipeline does for this
    shuffle (folds_random_NNN.csv) and outer fold.

    Returns:
        df_outer_train: Outer-training tiles (RangeIndex).
        df_outer_test: Outer-test tiles (RangeIndex).
    """

    outer_fold_assignments = tmf.assign_tile_folds(
        df_tiles,
        os.path.join(
            tmf.FOLDS_DIR,
            f'folds_random_{shuffle:03d}.csv'
        )
    )

    df_outer_train = df_tiles[
        outer_fold_assignments != outer_fold
    ].reset_index(drop=True)

    df_outer_test = df_tiles[
        outer_fold_assignments == outer_fold
    ].reset_index(drop=True)

    return df_outer_train, df_outer_test


def assign_inner_folds(
    df_outer_train,
    outer_fold
):
    """
    Assign the outer-training tiles to inner folds using
    inner_folds_<outer_fold>_data.csv, as the tile-level RFECV does.
    """

    return tmf.assign_tile_folds(
        df_outer_train,
        os.path.join(
            tmf.FOLDS_DIR,
            f'inner_folds_{outer_fold}_data.csv'
        )
    )


# ================================================================
# STAGE 1: GENERATE LOGISTIC RUN SCRIPTS
# ================================================================

def logistic_grid():
    """
    Yield (penalty, C, solver, l1_ratio) for every grid point.
    l1_ratio is None except for the elastic-net penalty.
    """

    for penalty in LOGISTIC_PENALTIES:
        for C in LOGISTIC_CS:

            if penalty == 'elasticnet':
                for l1_ratio in LOGISTIC_L1_RATIOS:
                    yield penalty, C, 'saga', l1_ratio

            else:
                for solver in ['liblinear', 'saga']:
                    yield penalty, C, solver, None


def write_logistic_run_scripts(
    shuffle,
    code_dir,
    run_key_path,
    script_prefix,
    module_name,
    extra_arguments=None,
    n_outer_folds=5
):
    """
    Write the logistic run key and one script per outer fold and
    grid point for one shuffle.

    The run key is rewritten from scratch. Run IDs start at 0
    in each outer fold. Each script imports module_name (from this
    folder) and calls its run_inner_cv_logistic().

    Parameters:
        code_dir: Directory for the scripts and run key.
        script_prefix: Start of each script name, e.g.
            'ecm_logistic_xgboost'.
        module_name: Model module whose run_inner_cv_logistic() the
            scripts call, e.g. 'ecm_patient_model_fitting'.
        extra_arguments: Further keyword arguments passed to
            run_inner_cv_logistic(), e.g. {'tile_model_type': 'xgboost'}.

    Returns:
        n_scripts: Number of scripts written.
    """

    extra_arguments = extra_arguments or {}

    os.makedirs(code_dir, exist_ok=True)

    n_scripts = 0

    with open(run_key_path, 'w') as run_key:

        for outer_fold in range(n_outer_folds):

            for run_id, (penalty, C, solver, l1_ratio) in enumerate(
                logistic_grid()
            ):

                run_key.write(
                    f'{logistic_run_name(outer_fold, run_id)}'
                    f' {outer_fold} {penalty} {C:f} {solver} {l1_ratio}\n'
                )

                script_path = os.path.join(
                    code_dir,
                    f'{script_prefix}'
                    f'_shuffle_{shuffle:03d}'
                    f'_outer_fold_{outer_fold:05d}'
                    f'_run_{run_id:05d}.py'
                )

                arguments = {
                    'shuffle': shuffle,
                    'outer_fold': outer_fold,
                    'run_id': run_id,
                    'penalty': penalty,
                    'C': C,
                    'solver': solver,
                    'l1_ratio': l1_ratio,
                    **extra_arguments
                }

                argument_lines = ''.join(
                    f'    {name}={value!r},\n'
                    for name, value in arguments.items()
                ).rstrip(',\n') + '\n'

                with open(script_path, 'w') as script:
                    script.write(
                        'import sys\n'
                        '\n'
                        f'sys.path.insert(0, {PATIENT_MODULE_DIR!r})\n'
                        '\n'
                        f'import {module_name} as model_module\n'
                        '\n'
                        'model_module.run_inner_cv_logistic(\n'
                        f'{argument_lines}'
                        ')\n'
                    )

                n_scripts += 1

    return n_scripts


# ================================================================
# STAGE 2: INNER-CV EVALUATION (ONE GRID POINT)
# ================================================================

def evaluate_inner_test_patients(
    logistic_model,
    df_test_patients,
    combination,
    inner_fold
):
    """
    Evaluate a fitted logistic regression on the inner-test patients
    at every tile-count threshold.

    Tile-count thresholds with fewer than MIN_TEST_PATIENTS test
    patients are skipped.

    Parameters:
        logistic_model: Logistic regression fitted on the inner-training
            patients using the features in combination.
        combination: Tuple of feature names.

    Returns:
        f1_threshold_frames: F1 scores by classification probability
            threshold (one DataFrame per tile-count threshold).
        metrics_rows: Standard metrics (one dict per tile-count
            threshold).
        prediction_frames: Test-patient predictions (one DataFrame per
            tile-count threshold).
    """

    classification_probability_thresholds = np.linspace(0.01, 0.99, 99)

    f1_threshold_frames = []
    metrics_rows = []
    prediction_frames = []

    for tile_count_threshold in TILE_COUNT_THRESHOLDS:

        test_patients = df_test_patients[
            df_test_patients['n_tiles'] >= tile_count_threshold
        ]

        n_test_patients = len(test_patients)

        if n_test_patients < MIN_TEST_PATIENTS:
            continue

        X_test = test_patients[list(combination)]
        y_test = test_patients['case']

        y_pred_proba = logistic_model.predict_proba(X_test)[:, 1]
        y_pred = logistic_model.predict(X_test)

        # ------------------------------------------------------------
        # F1 across probability thresholds
        # ------------------------------------------------------------

        f1_recurrence = []
        f1_nonrecurrence = []

        for probability_threshold in classification_probability_thresholds:

            predicted_y = (y_pred_proba >= probability_threshold).astype(int)

            f1_recurrence.append(
                f1_score(y_test, predicted_y, pos_label=1)
            )

            f1_nonrecurrence.append(
                f1_score(y_test, predicted_y, pos_label=0)
            )

        n_thresholds = len(classification_probability_thresholds)

        f1_threshold_frames.append(pd.DataFrame({
            'combination': [combination] * n_thresholds,
            'fold': [inner_fold] * n_thresholds,
            'tile_count_threshold': [tile_count_threshold] * n_thresholds,
            'test_size': [n_test_patients] * n_thresholds,
            'classification_probability_threshold':
                classification_probability_thresholds,
            'f1_recur': f1_recurrence,
            'f1_nonrecur': f1_nonrecurrence
        }))

        # ------------------------------------------------------------
        # Standard metrics
        # ------------------------------------------------------------

        f1_recurrence_score = f1_score(y_test, y_pred, pos_label=1)
        f1_nonrecurrence_score = f1_score(y_test, y_pred, pos_label=0)

        metrics_rows.append({
            'combination': combination,
            'fold': inner_fold,
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'f1_score_recur': f1_recurrence_score,
            'f1_score_nonrecur': f1_nonrecurrence_score,
            'f1_score_average': np.mean([
                f1_recurrence_score,
                f1_nonrecurrence_score
            ]),
            'f1_score_max_derivative': np.max(
                np.abs(np.diff(np.asarray(f1_recurrence)))
            ),
            'accuracy': accuracy_score(y_test, y_pred),
            'tile_count_threshold': tile_count_threshold,
            'test_size': n_test_patients
        })

        # ------------------------------------------------------------
        # Predictions
        # ------------------------------------------------------------

        prediction_frames.append(pd.DataFrame({
            'y_true': y_test.values,
            'y_pred_prob': y_pred_proba,
            'combination': [combination] * len(y_test),
            'fold': [inner_fold] * len(y_test),
            'tile_count_threshold': [tile_count_threshold] * len(y_test)
        }))

    return f1_threshold_frames, metrics_rows, prediction_frames


def save_inner_cv_results(
    output_dir,
    outer_fold,
    run_id,
    data_type,
    metrics_rows,
    f1_threshold_frames,
    prediction_frames
):
    """
    Write the inner-CV results of one run (metrics, F1 by probability
    threshold and predictions) to <output_dir>/fold_NNNNN/run_NNNNN/.
    """

    run_dir = os.path.join(
        output_dir,
        f'fold_{outer_fold:05d}',
        f'run_{run_id:05d}'
    )

    os.makedirs(run_dir, exist_ok=True)

    run_prefix = (
        f'outer_fold_{outer_fold:05d}'
        f'_run_{run_id:05d}'
        '_inner_cv_'
    )

    output_files = {
        f'metrics_patient_level_{data_type}':
            pd.DataFrame(metrics_rows),
        f'f1_probability_threshold_patient_level_{data_type}':
            pd.concat(f1_threshold_frames, ignore_index=True),
        f'probability_predictions_patient_level_{data_type}':
            pd.concat(prediction_frames, ignore_index=True),
    }

    for suffix, output_df in output_files.items():

        output_df.to_csv(
            os.path.join(run_dir, f'{run_prefix}{suffix}.csv'),
            index=False
        )


# ================================================================
# STAGE 3: COMBINE INNER-CV RESULTS
# ================================================================

def load_csv_data(csv_path):

    return pd.read_csv(
        csv_path,
        low_memory=False
    )


def parse_inner_cv_csv_path(csv_path):
    """
    Get (outer_fold, run_id) from an inner-CV result filename,
    e.g. outer_fold_00002_run_00017_inner_cv_....csv -> (2, 17).
    """

    filename = os.path.basename(csv_path)

    parts = filename.split('_inner_cv_')[0].split('_')

    # ['outer', 'fold', '00002', 'run', '00017']
    return int(parts[2]), int(parts[4])


def performance_results_df_generator(
    csv_paths,
    df_logistic,
    tile_count_thresholds,
    output_dir,
    data_type
):
    """
    Average the inner-CV F1 scores (per probability threshold) and
    ROC-AUC of every run, feature combination and tile-count threshold.
    """

    probability_thresholds = np.linspace(0.99, 0.01, 99)

    known_run_names = set(df_logistic['run_name'])

    performance_frames = []

    last_metrics_location = None
    last_metrics_df = None

    for csv_path in csv_paths:

        print(csv_path)

        df_input = load_csv_data(csv_path)

        # ========================================================
        # RUN INFORMATION
        # ========================================================

        outer_fold, run_id = parse_inner_cv_csv_path(csv_path)

        run_name = logistic_run_name(outer_fold, run_id)

        if run_name not in known_run_names:
            raise ValueError(
                f'{run_name} ({csv_path}) is not in the logistic run key.'
            )

        # ========================================================
        # CORRESPONDING METRICS CSV
        # ========================================================

        metrics_location = os.path.join(
            output_dir,
            f'fold_{outer_fold:05d}',
            f'run_{run_id:05d}',
            f'outer_fold_{outer_fold:05d}_run_{run_id:05d}'
            f'_inner_cv_metrics_patient_level_{data_type}.csv'
        )

        if metrics_location != last_metrics_location:

            try:
                last_metrics_df = pd.read_csv(metrics_location)

            except (FileNotFoundError, pd.errors.EmptyDataError):
                last_metrics_df = None

            last_metrics_location = metrics_location

        # ========================================================
        # COMBINATIONS AND TILE-COUNT THRESHOLDS
        # ========================================================

        for unique_combination in df_input['combination'].unique():

            df_combination_subset = df_input[
                df_input['combination'] == unique_combination
            ]

            for tile_count_threshold in tile_count_thresholds:

                df_threshold_subset = df_combination_subset[
                    df_combination_subset['tile_count_threshold']
                    == tile_count_threshold
                ]

                mean_f1_score_recur = []
                mean_f1_score_nonrecur = []

                for classification_probability_threshold in (
                    probability_thresholds
                ):

                    mask = np.isclose(
                        df_threshold_subset[
                            'classification_probability_threshold'
                        ],
                        classification_probability_threshold,
                        atol=1e-8
                    )

                    mean_f1_score_recur.append(
                        df_threshold_subset.loc[mask, 'f1_recur'].mean()
                    )

                    mean_f1_score_nonrecur.append(
                        df_threshold_subset.loc[mask, 'f1_nonrecur'].mean()
                    )

                if last_metrics_df is not None:

                    mean_roc_auc = last_metrics_df.loc[
                        (last_metrics_df['combination'] == unique_combination)
                        & (last_metrics_df['tile_count_threshold']
                           == tile_count_threshold),
                        'roc_auc'
                    ].mean()

                else:

                    mean_roc_auc = np.nan

                performance_frames.append(pd.DataFrame({
                    'outer_fold': outer_fold,
                    'run': run_id,
                    'run_name': run_name,
                    'combination': unique_combination,
                    'tile_count_threshold': tile_count_threshold,
                    'mean_f1_score_recur': mean_f1_score_recur,
                    'mean_f1_score_nonrecur': mean_f1_score_nonrecur,
                    'classification_probability_threshold':
                        probability_thresholds,
                    'mean_roc_auc': mean_roc_auc
                }))

    if not performance_frames:
        return pd.DataFrame()

    return pd.concat(
        performance_frames,
        axis=0,
        ignore_index=True
    )


def combine_inner_cv_results(
    output_dir,
    run_key_path,
    data_type,
    output_file
):
    """
    Combine the inner-CV F1 and ROC-AUC results of every outer fold
    and run of one shuffle (found under output_dir) into a single
    performance CSV, used for model and threshold selection.
    """

    df_logistic = load_logistic_run_key(run_key_path)

    csv_paths = sorted(glob(os.path.join(
        output_dir,
        'fold_*',
        'run_*',
        'outer_fold_*_run_*_inner_cv_'
        f'f1_probability_threshold_patient_level_{data_type}.csv'
    )))

    if len(csv_paths) == 0:
        raise FileNotFoundError(
            'No patient-level F1 probability-threshold CSV files '
            f'found in {output_dir}'
        )

    print(f'Found {len(csv_paths)} F1 performance CSV files.')

    performance_results_df = performance_results_df_generator(
        csv_paths,
        df_logistic,
        TILE_COUNT_THRESHOLDS,
        output_dir,
        data_type
    )

    performance_results_df.to_csv(
        output_file,
        index=False
    )

    print(f'Saved performance results to:\n{output_file}')


# ================================================================
# STAGE 4: SELECTION USING INNER-CV RESULTS ONLY
# ================================================================

def select_best_probability_threshold(
    performance_results_df,
    f1_score_thresholds
):
    """
    Select the best classification probability threshold.

    For each outer fold, feature combination and tile-count threshold,
    selects the probability threshold using the specified F1-score
    criterion, recurrent F1-score, and ROC-AUC tie-breakers.
    """

    selected_rows = []

    outer_folds = performance_results_df['outer_fold'].unique()
    combinations = performance_results_df['combination'].unique()
    tile_count_thresholds = (
        performance_results_df['tile_count_threshold'].unique()
    )

    for outer_fold in outer_folds:

        df_outer_fold = performance_results_df[
            performance_results_df['outer_fold'] == outer_fold
        ]

        for combination in combinations:

            df_combination = df_outer_fold[
                df_outer_fold['combination'] == combination
            ]

            for tile_count_threshold in tile_count_thresholds:

                df_threshold = df_combination[
                    df_combination['tile_count_threshold']
                    == tile_count_threshold
                ]

                # Require recurrent F1 to be at least as high
                # as non-recurrent F1.
                df_threshold = df_threshold[
                    df_threshold['mean_f1_score_recur']
                    >= df_threshold['mean_f1_score_nonrecur']
                ]

                for f1_score_lower in f1_score_thresholds:

                    df_lower = df_threshold[
                        df_threshold['mean_f1_score_nonrecur']
                        >= f1_score_lower
                    ].copy()

                    if len(df_lower) == 0:
                        continue

                    # Maximise recurrent F1.
                    df_lower = df_lower[
                        df_lower['mean_f1_score_recur']
                        == np.max(df_lower['mean_f1_score_recur'])
                    ].copy()

                    # Tie-break using ROC-AUC.
                    df_lower = df_lower[
                        df_lower['mean_roc_auc']
                        == np.max(df_lower['mean_roc_auc'])
                    ].copy()

                    # Final tie-break using the probability threshold
                    # closest to the median.
                    df_lower['distance_to_median'] = (
                        df_lower['classification_probability_threshold']
                        - df_lower[
                            'classification_probability_threshold'
                        ].median()
                    ).abs()

                    df_lower = (
                        df_lower
                        .sort_values('distance_to_median')
                        .reset_index(drop=True)
                    )

                    selected_rows.append(df_lower.iloc[0].copy())

                    break

    probability_threshold_df = pd.DataFrame(selected_rows)

    if 'distance_to_median' in probability_threshold_df.columns:
        probability_threshold_df = probability_threshold_df.drop(
            columns=['distance_to_median']
        )

    return probability_threshold_df


def select_best_tile_threshold(
    probability_threshold_df,
    f1_score_thresholds
):
    """
    Select the best tile-count threshold for each feature combination
    and each maximum tile-count threshold (cap).

    For each combination and each cap T, only tile-count thresholds
    <= T are considered (as in the original graded_f1score_per_threshold),
    giving one row per (combination, cap) with the cap recorded in
    'max_tile_count_threshold'. The selection uses the specified
    non-recurrent F1-score criterion, recurrent F1-score, ROC-AUC,
    and the median tile-count threshold as the final tie-breaker.

    Input rows (from select_best_probability_threshold) already have
    recurrent F1 >= non-recurrent F1. Uses inner-CV results only.
    """

    selected_rows = []

    tile_count_caps = sorted(
        probability_threshold_df['tile_count_threshold'].unique()
    )

    for combination in probability_threshold_df['combination'].unique():

        df_combination = probability_threshold_df[
            probability_threshold_df['combination'] == combination
        ]

        for tile_count_cap in tile_count_caps:

            df_threshold = df_combination[
                df_combination['tile_count_threshold'] <= tile_count_cap
            ]

            for f1_score_lower in f1_score_thresholds:

                df_lower = df_threshold[
                    df_threshold['mean_f1_score_nonrecur'] >= f1_score_lower
                ].copy()

                if len(df_lower) == 0:
                    continue

                # Maximise recurrent F1.
                df_lower = df_lower[
                    df_lower['mean_f1_score_recur']
                    == np.max(df_lower['mean_f1_score_recur'])
                ].copy()

                # Break ties using ROC-AUC.
                df_lower = df_lower[
                    df_lower['mean_roc_auc']
                    == np.max(df_lower['mean_roc_auc'])
                ].copy()

                # Break remaining ties using the median tile-count
                # threshold.
                df_lower['distance_to_median'] = (
                    df_lower['tile_count_threshold']
                    - df_lower['tile_count_threshold'].median()
                ).abs()

                df_lower = (
                    df_lower
                    .sort_values('distance_to_median')
                    .reset_index(drop=True)
                )

                selected_row = df_lower.iloc[0].copy()
                selected_row['max_tile_count_threshold'] = tile_count_cap

                selected_rows.append(selected_row)

                break

    selected_df = pd.DataFrame(selected_rows).reset_index(drop=True)

    if 'distance_to_median' in selected_df.columns:
        selected_df = selected_df.drop(columns=['distance_to_median'])

    return selected_df


def select_final_configuration(
    inner_selection_df,
    f1_score_thresholds,
    max_tile_count_threshold=None
):
    """
    Select the final model for one outer fold from the inner-CV
    selections, choosing between feature combinations.

    As in the original generate_inner_probabilities_for_optimum_inner_model:
        1. Keep rows whose cap equals max_tile_count_threshold
           (default: the largest cap present, i.e. 35 =
           max(TILE_COUNT_THRESHOLDS) whenever it has results).
        2. If any row has recurrent F1 >= non-recurrent F1, keep only
           such rows.
        3. Take the first achievable non-recurrent F1 lower bound.
        4. Maximise recurrent F1, then mean ROC-AUC.
        5. Break remaining ties using the classification probability
           threshold closest to the median.

    Uses inner-CV results only.

    Parameters:
        inner_selection_df: Output of select_best_tile_threshold()
            (the saved inner-CV selected-configuration file).

    Returns:
        position: Row position of the selected configuration in
            inner_selection_df (and in the matching outer-test file).
        row: The selected row.
    """

    df_threshold = inner_selection_df.reset_index(drop=True)

    # The largest cap considers every tile-count threshold. It equals
    # max(TILE_COUNT_THRESHOLDS) (35) unless no inner fold had enough
    # test patients at the highest thresholds, in which case the largest
    # cap present covers exactly the same thresholds.
    if max_tile_count_threshold is None:
        max_tile_count_threshold = (
            df_threshold['max_tile_count_threshold'].max()
        )

    df_threshold = df_threshold[
        df_threshold['max_tile_count_threshold'] == max_tile_count_threshold
    ]

    if (
        np.max(df_threshold['mean_f1_score_recur'])
        >= np.max(df_threshold['mean_f1_score_nonrecur'])
    ):
        df_threshold = df_threshold[
            df_threshold['mean_f1_score_recur']
            >= df_threshold['mean_f1_score_nonrecur']
        ]

    for f1_score_lower in f1_score_thresholds:

        df_lower = df_threshold[
            df_threshold['mean_f1_score_nonrecur'] >= f1_score_lower
        ].copy()

        if len(df_lower) == 0:
            continue

        df_lower = df_lower[
            df_lower['mean_f1_score_recur']
            == np.max(df_lower['mean_f1_score_recur'])
        ].copy()

        df_lower = df_lower[
            df_lower['mean_roc_auc'] == np.max(df_lower['mean_roc_auc'])
        ].copy()

        df_lower['distance_to_median'] = (
            df_lower['classification_probability_threshold']
            - df_lower['classification_probability_threshold'].median()
        ).abs()

        # The index still holds the row positions.
        df_lower = df_lower.sort_values('distance_to_median')

        position = int(df_lower.index[0])

        return position, df_lower.iloc[0].drop('distance_to_median')

    raise ValueError(
        'No inner-CV configuration meets any of the F1-score '
        'thresholds.'
    )


# ================================================================
# OUTER-TEST EVALUATION AND PATIENT PROBABILITIES
# ================================================================

def evaluate_logistic_model(
    selected_configurations_df,
    df_logistic,
    df_test_patients,
    df_train_patients,
    shuffle,
    outer_fold
):
    """
    Fit and evaluate patient-level logistic regression models.

    For each selected configuration, fits the logistic regression on
    the training patients and evaluates it on the test patients that
    meet the selected tile-count threshold, using the selected
    classification probability threshold.
    """

    results = []

    logistic_params = df_logistic.set_index('run_name')

    print(f'Evaluating {len(selected_configurations_df)} configurations')

    for _, row in selected_configurations_df.iterrows():

        combination = row['combination']
        tile_count_threshold = row['tile_count_threshold']
        classification_probability_threshold = row[
            'classification_probability_threshold'
        ]

        print(combination)

        logistic_model = create_logistic_model(
            logistic_params.loc[row['run_name']]
        )

        feature_columns = list(ast.literal_eval(combination))

        # ========================================================
        # FIT ON TRAINING PATIENTS, PREDICT TEST PATIENTS
        # ========================================================

        df_test_thresholded = df_test_patients[
            df_test_patients['n_tiles'] >= tile_count_threshold
        ]

        y_test = df_test_thresholded['case']

        logistic_model.fit(
            df_train_patients[feature_columns],
            df_train_patients['case']
        )

        y_pred_proba = logistic_model.predict_proba(
            df_test_thresholded[feature_columns]
        )[:, 1]

        y_pred = (
            y_pred_proba >= classification_probability_threshold
        ).astype(int)

        # ========================================================
        # PERFORMANCE METRICS
        # ========================================================

        confusion_matrix_results = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        precision, recall, fscore, _ = precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=[0, 1],
            zero_division=0
        )

        results.append({
            'shuffle': shuffle,
            'fold': outer_fold,
            'run_name': row['run_name'],
            'combination': combination,
            'logistic_model': logistic_model,
            'tile_count_threshold': tile_count_threshold,
            'max_tile_count_threshold': row.get('max_tile_count_threshold'),
            'classification_probability_threshold':
                classification_probability_threshold,
            'n_patients': len(df_test_thresholded),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score_recur': fscore[1],
            'f1_score_nonrecur': fscore[0],
            'f1_score_average': np.mean(fscore),
            'true_recur_1_1': confusion_matrix_results[1][1],
            'false_recur_0_1': confusion_matrix_results[0][1],
            'true_nonrecur_0_0': confusion_matrix_results[0][0],
            'false_nonrecur_1_0': confusion_matrix_results[1][0],
            'precision_nonrecur': precision[0],
            'recall_nonrecur': recall[0],
            'precision_recur': precision[1],
            'recall_recur': recall[1]
        })

    return pd.DataFrame(results)


def predict_selected_model_patients(
    selected_row,
    df_logistic,
    df_train_patients,
    df_test_patients,
    feature_means,
    feature_stds,
    shuffle,
    outer_fold
):
    """
    Fit the selected logistic regression on the training patients and
    return the recurrence probability of each test patient that meets
    its tile-count threshold.

    Used for both the outer-test and the inner-test patients, so both
    prediction files have the same columns.

    Parameters:
        selected_row: The selected configuration (a row of the
            inner-CV selected-configuration table).
        feature_means, feature_stds: The training standardisation
            (Series indexed by feature name), used to return the
            standardised patient features in their original units.

    Returns:
        df_predictions: One row per test patient.
    """

    combination_list = list(ast.literal_eval(selected_row['combination']))
    tile_count_threshold = selected_row['tile_count_threshold']

    logistic_model = create_logistic_model(
        df_logistic.set_index('run_name').loc[selected_row['run_name']]
    )

    logistic_model.fit(
        df_train_patients[combination_list],
        df_train_patients['case']
    )

    df_predictions = df_test_patients[
        df_test_patients['n_tiles'] >= tile_count_threshold
    ].copy()

    df_predictions['recurrence_probability'] = (
        logistic_model.predict_proba(
            df_predictions[combination_list]
        )[:, 1]
    )

    df_predictions['fold'] = outer_fold
    df_predictions['shuffle'] = shuffle
    df_predictions['run'] = selected_row['run']
    df_predictions['run_name'] = selected_row['run_name']
    df_predictions['combination'] = selected_row['combination']
    df_predictions['tile_count_threshold'] = tile_count_threshold
    df_predictions['classification_probability_threshold'] = (
        selected_row['classification_probability_threshold']
    )

    if 'max_tile_count_threshold' in selected_row:
        df_predictions['max_tile_count_threshold'] = (
            selected_row['max_tile_count_threshold']
        )

    # Convert the standardised features back to original units.
    scaled_features = list(feature_means.index)

    df_predictions[scaled_features] = (
        df_predictions[scaled_features] * feature_stds
    ) + feature_means

    return df_predictions

"""
ECM patient-level recurrence models.

Tile-level recurrence probabilities from the selected tile model
(tile_model_fitting, task recur_vs_nonrecur_<model>) are aggregated
to patient level (mean, standard deviation and maximum probability)
and used as features for a patient-level logistic regression.

Pipeline, for each shuffle (fold assignment folds_random_NNN.csv):

    1. write_logistic_scripts()      write the logistic run key and
                                     one script per grid point
    2. (run the scripts)             each calls run_inner_cv_logistic()
    3. generate_f1_score_csv()       combine the inner-CV results
    4. run_ecm_patient_level_nested_cv()
                                     select using inner CV only, then
                                     evaluate on the outer test fold;
                                     saves the final model's outer-test
                                     performance and patient
                                     probabilities
    5. generate_optimal_ecm_inner_model_predictions()
                                     inner-test patient probabilities
                                     of the final (inner-CV chosen)
                                     model, one file per inner fold

All model, threshold and feature-combination choices use inner-CV
results only; the outer test fold is used once, for evaluation.

ecm_patient_output_generator.py runs these stages.
"""

import ast
import itertools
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

ECM_MODULE_DIR = os.path.dirname(
    os.path.abspath(__file__)
).replace(os.sep, '/')

TILE_MODULE_DIR = os.path.join(
    os.path.dirname(ECM_MODULE_DIR),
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

# Patient-level features aggregated from the tile probabilities.
PATIENT_MODEL_FEATURES = ['mean_prob', 'std_prob', 'max_prob']

N_INNER_FOLDS = 5

# Inner-CV results with fewer test patients than this are skipped.
MIN_TEST_PATIENTS = 5

# Logistic-regression hyperparameter grid.
LOGISTIC_PENALTIES = ['l1', 'l2', 'elasticnet']
LOGISTIC_CS = [10**x for x in range(-4, 5)]
LOGISTIC_L1_RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]

DATA_TYPE = 'ecm'


# ================================================================
# PATHS
# ================================================================

# Patient-level code and outputs sit next to the tile-level ones:
#   <...>/model_evaluation/patient_level/ecm_logistic_<model>/shuffle_NNN/
#   <FEATURE_DIR>/patient_level/ecm_logistic_<model>/shuffle_NNN/

PATIENT_CODE_PARENT_DIR = (
    os.path.dirname(tmf.CODE_PARENT_DIR.rstrip('/'))
    + '/patient_level/'
)

PATIENT_FEATURE_DIR = tmf.FEATURE_DIR + 'patient_level/'


def ecm_task_name(tile_model_type):
    """Name of the ECM task for a given tile model type."""

    return 'ecm_logistic_' + tile_model_type


def ecm_code_dir(shuffle, tile_model_type):
    """Directory for the generated scripts and logistic run key."""

    return (
        PATIENT_CODE_PARENT_DIR
        + ecm_task_name(tile_model_type)
        + f'/shuffle_{shuffle:03d}/'
    )


def ecm_output_dir(shuffle, tile_model_type):
    """Directory for the ECM results of one shuffle."""

    return (
        PATIENT_FEATURE_DIR
        + ecm_task_name(tile_model_type)
        + f'/shuffle_{shuffle:03d}/'
    )


def logistic_run_key_path(shuffle, tile_model_type):
    """Path of the logistic-regression run key for one shuffle."""

    return os.path.join(
        ecm_code_dir(shuffle, tile_model_type),
        f'{ecm_task_name(tile_model_type)}_shuffle_{shuffle:03d}_runkey.txt'
    )


def performance_results_path(shuffle, tile_model_type):
    """Path of the combined inner-CV performance CSV."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        'mean_inner_f1_score_plus_roc_auc_'
        f'all_probability_thresholds_{DATA_TYPE}.csv'
    )


def inner_selection_path(shuffle, outer_fold, subfile_name, tile_model_type):
    """Inner-CV selected configurations for one outer fold."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_inner_cv_selected_configuration_'
        f'{subfile_name}_performance_roc_auc_added.csv'
    )


def outer_test_path(shuffle, outer_fold, subfile_name, tile_model_type):
    """Outer-test performance of every inner-CV selected configuration,
    row for row with inner_selection_path()."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_outer_test_{subfile_name}'
        '_performance_roc_auc_added.csv'
    )


def final_model_path(shuffle, outer_fold, subfile_name, tile_model_type):
    """Final model (chosen on inner CV) with its outer-test performance."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_final_model_{subfile_name}'
        '_inner_cv_selected_outer_test_performance.csv'
    )


def inner_predictions_path(
    shuffle,
    outer_fold,
    inner_fold,
    subfile_name,
    tile_model_type
):
    """Inner-test patient probabilities of the final model for one
    inner fold (read by the PSA + ECM analysis, load_inner_data)."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_inner_fold_{inner_fold:05d}_'
        f'{subfile_name}_shuffle_{shuffle:03d}_'
        'selected_model_from_inner_ecm_patient_probabilities.csv'
    )


def outer_predictions_path(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type
):
    """Outer-test patient probabilities of the final model (read by
    the PSA + ECM analysis, load_outer_data)."""

    return os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_'
        f'{subfile_name}_shuffle_{shuffle:03d}_'
        'selected_model_from_inner_ecm_patient_probabilities.csv'
    )


def logistic_run_name(outer_fold, run_id):
    """Run name used in the logistic run key."""

    return f'Fold_{outer_fold:05d}_Run_{run_id:05d}'


# ================================================================
# LOGISTIC RUN KEY AND MODEL
# ================================================================

def load_logistic_run_key(run_key_path):
    """
    Load the logistic-regression run key written by
    write_logistic_scripts().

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
            'write_logistic_scripts(), which rewrites the run key.'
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
# TILE PROBABILITIES TO PATIENT FEATURES
# ================================================================

def aggregate_tile_probabilities_to_patients(
    pred_proba,
    df_tiles,
    unique_patients
):
    """
    Aggregate tile-level prediction probabilities to patient level.

    Calculates the number of tiles and the mean, standard deviation
    and maximum prediction probability for each patient. Patients with
    one tile get a standard deviation of 0.
    """

    if isinstance(unique_patients, str):
        unique_patients = [unique_patients]

    patient_results = []

    for patient_id in unique_patients:

        patient_mask = (df_tiles['patient_id'] == patient_id).to_numpy()

        patient_df = df_tiles[patient_mask]
        patient_proba = pred_proba[patient_mask]

        patient_results.append({
            'patient_id': patient_id,
            'gleason': patient_df['gleason'].unique()[0],
            'case': patient_df['case'].unique()[0],
            'n_tiles': len(patient_proba),
            'mean_prob': np.mean(patient_proba),
            'std_prob': (
                np.std(patient_proba, ddof=1)
                if len(patient_proba) > 1 else np.nan
            ),
            'max_prob': np.max(patient_proba)
        })

    df_patients = pd.DataFrame(patient_results)

    df_patients['std_prob'] = df_patients['std_prob'].fillna(0)

    return df_patients


def tile_probabilities_to_patient_features(
    tile_model,
    rfe_model,
    df_train_tiles,
    df_test_tiles
):
    """
    Fit the tile model on the training tiles and turn its tile
    probabilities into standardised patient-level features.

    Uses the RFE-selected features of rfe_model. Standardisation
    uses the training patients only.

    Returns:
        df_train_patients: Patient features for the training patients.
        df_test_patients: Patient features for the test patients.
        feature_means: Training means of PATIENT_MODEL_FEATURES.
        feature_stds: Training standard deviations.
    """

    # ============================================================
    # TILE FEATURES
    # ============================================================

    X_train = df_train_tiles.drop(
        tmf.RECURRENCE_EXCLUDE_COLUMNS,
        axis=1
    )

    X_test = df_test_tiles.drop(
        tmf.RECURRENCE_EXCLUDE_COLUMNS,
        axis=1
    ).reindex(
        columns=X_train.columns
    )

    X_train_rfe, X_test_rfe = tmf.select_rfe_features(
        X_train,
        X_test,
        rfe_model,
        tmf.MAX_RANK
    )

    # ============================================================
    # FIT TILE MODEL AND PREDICT
    # ============================================================

    tile_model.fit(
        X_train_rfe,
        df_train_tiles['case']
    )

    train_pred_proba = tile_model.predict_proba(X_train_rfe)[:, 1]
    test_pred_proba = tile_model.predict_proba(X_test_rfe)[:, 1]

    # ============================================================
    # AGGREGATE TO PATIENT LEVEL
    # ============================================================

    df_train_patients = aggregate_tile_probabilities_to_patients(
        train_pred_proba,
        df_train_tiles,
        df_train_tiles['patient_id'].unique()
    )

    df_test_patients = aggregate_tile_probabilities_to_patients(
        test_pred_proba,
        df_test_tiles,
        df_test_tiles['patient_id'].unique()
    )

    # ============================================================
    # STANDARDISE USING TRAINING PATIENTS ONLY
    # ============================================================

    feature_means = df_train_patients[PATIENT_MODEL_FEATURES].mean()
    feature_stds = df_train_patients[PATIENT_MODEL_FEATURES].std()

    df_train_patients[PATIENT_MODEL_FEATURES] = (
        df_train_patients[PATIENT_MODEL_FEATURES] - feature_means
    ) / feature_stds

    df_test_patients[PATIENT_MODEL_FEATURES] = (
        df_test_patients[PATIENT_MODEL_FEATURES] - feature_means
    ) / feature_stds

    return df_train_patients, df_test_patients, feature_means, feature_stds


# ================================================================
# OUTER AND INNER FOLDS
# ================================================================

def prepare_outer_fold(
    shuffle,
    outer_fold,
    tile_model_type
):
    """
    Load the recurrence tiles, split them into outer training and
    test tiles, and load the tile model selected for this outer fold.

    The split and the tile model are exactly those of the tile-level
    recurrence pipeline for this shuffle and outer fold.

    Returns:
        df_outer_train: Outer-training tiles (RangeIndex).
        df_outer_test: Outer-test tiles (RangeIndex).
        rfe_model: Selected RFECV object.
        tile_model: Unfitted tile classifier with the selected
            hyperparameters.
    """

    df_tiles = tmf.load_recurrence_tiles()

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

    _, rfe_model, tile_model = tmf.load_best_recurrence_model(
        shuffle,
        outer_fold,
        tile_model_type
    )

    return df_outer_train, df_outer_test, rfe_model, tile_model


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


def write_logistic_scripts(
    shuffle,
    tile_model_type='xgboost',
    n_outer_folds=5
):
    """
    Write the logistic run key and one script per outer fold and
    grid point for one shuffle.

    The run key is rewritten from scratch. Run IDs start at 0
    in each outer fold. Each script calls run_inner_cv_logistic().

    Returns:
        n_scripts: Number of scripts written.
    """

    code_dir = ecm_code_dir(shuffle, tile_model_type)

    os.makedirs(code_dir, exist_ok=True)

    run_key_path = logistic_run_key_path(shuffle, tile_model_type)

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
                    f'{ecm_task_name(tile_model_type)}'
                    f'_shuffle_{shuffle:03d}'
                    f'_outer_fold_{outer_fold:05d}'
                    f'_run_{run_id:05d}.py'
                )

                with open(script_path, 'w') as script:
                    script.write(
                        'import sys\n'
                        '\n'
                        f'sys.path.insert(0, {ECM_MODULE_DIR!r})\n'
                        '\n'
                        'import ecm_patient_model_fitting as ecm\n'
                        '\n'
                        'ecm.run_inner_cv_logistic(\n'
                        f'    shuffle={shuffle},\n'
                        f'    outer_fold={outer_fold},\n'
                        f'    run_id={run_id},\n'
                        f'    penalty={penalty!r},\n'
                        f'    C={C!r},\n'
                        f'    solver={solver!r},\n'
                        f'    l1_ratio={l1_ratio!r},\n'
                        f'    tile_model_type={tile_model_type!r}\n'
                        ')\n'
                    )

                n_scripts += 1

    return n_scripts


# ================================================================
# STAGE 2: INNER-CV LOGISTIC RUN (ONE GRID POINT)
# ================================================================

def run_inner_cv_logistic(
    shuffle,
    outer_fold,
    run_id,
    penalty,
    C,
    solver,
    l1_ratio,
    tile_model_type='xgboost'
):
    """
    Evaluate one logistic-regression configuration by inner CV
    within one outer fold.

    For each inner fold the tile model (selected for this outer fold)
    is fitted on the inner-training tiles, its probabilities are
    aggregated to patient features, and a logistic regression is
    fitted for every combination of patient features. Each model is
    evaluated on the inner-test patients for every tile-count
    threshold and classification probability threshold.

    Writes three CSVs (metrics, F1 by probability threshold and
    predictions) to <output>/fold_NNNNN/run_NNNNN/.
    """

    logistic_model = LogisticRegression(
        penalty=penalty,
        C=C,
        solver=solver,
        l1_ratio=l1_ratio,
        max_iter=1000,
        random_state=8
    )

    df_outer_train, _, rfe_model, tile_model = prepare_outer_fold(
        shuffle,
        outer_fold,
        tile_model_type
    )

    inner_fold_assignments = assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    classification_probability_thresholds = np.linspace(0.01, 0.99, 99)

    metrics_results = []
    f1_threshold_results = []
    prediction_results = []

    for inner_fold in range(N_INNER_FOLDS):

        print(f'inner fold {inner_fold}')

        df_train_tiles = df_outer_train[
            inner_fold_assignments != inner_fold
        ].reset_index(drop=True)

        df_test_tiles = df_outer_train[
            inner_fold_assignments == inner_fold
        ].reset_index(drop=True)

        df_train_patients, df_test_patients, _, _ = (
            tile_probabilities_to_patient_features(
                tile_model,
                rfe_model,
                df_train_tiles,
                df_test_tiles
            )
        )

        # ========================================================
        # LOGISTIC REGRESSION FOR EACH FEATURE COMBINATION
        # ========================================================

        for r in range(1, len(PATIENT_MODEL_FEATURES) + 1):
            for combination in itertools.combinations(
                PATIENT_MODEL_FEATURES,
                r
            ):

                logistic_model.fit(
                    df_train_patients[list(combination)],
                    df_train_patients['case']
                )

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

                    # --------------------------------------------
                    # F1 across probability thresholds
                    # --------------------------------------------

                    f1_recurrence = []
                    f1_nonrecurrence = []

                    for probability_threshold in (
                        classification_probability_thresholds
                    ):

                        predicted_y = (
                            y_pred_proba >= probability_threshold
                        ).astype(int)

                        f1_recurrence.append(
                            f1_score(y_test, predicted_y, pos_label=1)
                        )

                        f1_nonrecurrence.append(
                            f1_score(y_test, predicted_y, pos_label=0)
                        )

                    n_thresholds = len(classification_probability_thresholds)

                    f1_threshold_results.append(pd.DataFrame({
                        'combination': [combination] * n_thresholds,
                        'fold': [inner_fold] * n_thresholds,
                        'tile_count_threshold':
                            [tile_count_threshold] * n_thresholds,
                        'test_size': [n_test_patients] * n_thresholds,
                        'classification_probability_threshold':
                            classification_probability_thresholds,
                        'f1_recur': f1_recurrence,
                        'f1_nonrecur': f1_nonrecurrence
                    }))

                    # --------------------------------------------
                    # Standard metrics
                    # --------------------------------------------

                    f1_recurrence_score = f1_score(
                        y_test, y_pred, pos_label=1
                    )

                    f1_nonrecurrence_score = f1_score(
                        y_test, y_pred, pos_label=0
                    )

                    metrics_results.append({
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

                    # --------------------------------------------
                    # Predictions
                    # --------------------------------------------

                    prediction_results.append(pd.DataFrame({
                        'y_true': y_test.values,
                        'y_pred_prob': y_pred_proba,
                        'combination': [combination] * len(y_test),
                        'fold': [inner_fold] * len(y_test),
                        'tile_count_threshold':
                            [tile_count_threshold] * len(y_test)
                    }))

    # ============================================================
    # SAVE RESULTS
    # ============================================================

    run_dir = os.path.join(
        ecm_output_dir(shuffle, tile_model_type),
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
        f'metrics_patient_level_{DATA_TYPE}':
            pd.DataFrame(metrics_results),
        f'f1_probability_threshold_patient_level_{DATA_TYPE}':
            pd.concat(f1_threshold_results, ignore_index=True),
        f'probability_predictions_patient_level_{DATA_TYPE}':
            pd.concat(prediction_results, ignore_index=True),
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


def generate_f1_score_csv(
    shuffle,
    tile_model_type='xgboost'
):
    """
    Combine the inner-CV F1 and ROC-AUC results of every outer fold
    and run of one shuffle into a single performance CSV, used for
    model and threshold selection.
    """

    output_dir = ecm_output_dir(shuffle, tile_model_type)

    df_logistic = load_logistic_run_key(
        logistic_run_key_path(shuffle, tile_model_type)
    )

    csv_paths = sorted(glob(os.path.join(
        output_dir,
        'fold_*',
        'run_*',
        'outer_fold_*_run_*_inner_cv_'
        f'f1_probability_threshold_patient_level_{DATA_TYPE}.csv'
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
        DATA_TYPE
    )

    output_file = performance_results_path(shuffle, tile_model_type)

    performance_results_df.to_csv(
        output_file,
        index=False
    )

    print(f'Saved performance results to:\n{output_file}')


# ================================================================
# STAGE 4: SELECTION AND OUTER EVALUATION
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

    Used for both the outer-test patients
    (run_ecm_patient_level_nested_cv) and the inner-test patients
    (generate_optimal_ecm_inner_model_predictions), so both files have
    the same columns.

    Parameters:
        selected_row: The selected configuration (a row of the
            inner-CV selected-configuration table).
        feature_means, feature_stds: The training standardisation, used
            to return the patient features in their original units.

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
    df_predictions['max_tile_count_threshold'] = (
        selected_row['max_tile_count_threshold']
    )

    # Convert ECM features back to original units.
    df_predictions[PATIENT_MODEL_FEATURES] = (
        df_predictions[PATIENT_MODEL_FEATURES] * feature_stds
    ) + feature_means

    return df_predictions


def run_ecm_patient_level_nested_cv(
    shuffle,
    outer_fold,
    subfile_name,
    f1_score_thresholds,
    tile_model_type='xgboost'
):
    """
    Final outer-fold evaluation of the ECM patient-level model.

    Inner CV selects, for each feature combination and tile-count cap,
    the logistic run, tile-count threshold and probability threshold
    (select_best_probability_threshold, select_best_tile_threshold).
    Here the tile model is fitted on all outer-training patients, the
    selected logistic models are fitted on the outer-training patients,
    and each is measured once on the untouched outer-test patients.

    Writes, row for row in the same order:
      - the inner-CV selected configurations (inner_selection_path);
      - their outer-test performance (outer_test_path);
    and the final model, chosen between the combinations using
    inner-CV results only (select_final_configuration), with its
    outer-test performance (final_model_path) and the recurrence
    probability of each outer-test patient (outer_predictions_path).
    """

    df_logistic = load_logistic_run_key(
        logistic_run_key_path(shuffle, tile_model_type)
    )

    # ============================================================
    # TILE MODEL ON THE OUTER FOLD
    # ============================================================

    # Fitted on outer-training patients only; scaling uses the
    # outer-training patients only.
    df_outer_train, df_outer_test, rfe_model, tile_model = (
        prepare_outer_fold(shuffle, outer_fold, tile_model_type)
    )

    df_train_patients, df_test_patients, feature_means, feature_stds = (
        tile_probabilities_to_patient_features(
            tile_model,
            rfe_model,
            df_outer_train,
            df_outer_test
        )
    )

    # ============================================================
    # SELECTION USING INNER-CV PERFORMANCE ONLY
    # ============================================================

    performance_results_df = pd.read_csv(
        performance_results_path(shuffle, tile_model_type)
    )

    # Probability threshold for each combination / tile threshold.
    probability_threshold_df = select_best_probability_threshold(
        performance_results_df,
        f1_score_thresholds
    )

    probability_threshold_df = probability_threshold_df[
        probability_threshold_df['outer_fold'] == outer_fold
    ].copy()

    print('The input probability_threshold_df is given by:')
    print(probability_threshold_df)

    # Tile-count threshold for each combination and tile-count cap.
    inner_selection_df = select_best_tile_threshold(
        probability_threshold_df,
        f1_score_thresholds
    )

    # ============================================================
    # OUTER-TEST EVALUATION
    # ============================================================

    # One outer-test row per inner-CV selected configuration, in the
    # same order.
    outer_test_df = evaluate_logistic_model(
        inner_selection_df,
        df_logistic,
        df_test_patients,
        df_train_patients,
        shuffle,
        outer_fold
    )

    outer_test_df.to_csv(
        outer_test_path(shuffle, outer_fold, subfile_name, tile_model_type),
        index=False
    )

    # Configurations selected by inner CV (model-selection output,
    # not an outer-test estimate).
    inner_selection_df.to_csv(
        inner_selection_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        ),
        index=False
    )

    # ============================================================
    # FINAL MODEL: CHOSEN ON INNER CV, REPORTED ON OUTER TEST
    # ============================================================

    position, final_row = select_final_configuration(
        inner_selection_df,
        f1_score_thresholds
    )

    final_model_df = pd.concat(
        [
            inner_selection_df.iloc[[position]]
            .reset_index(drop=True)
            .add_prefix('inner_'),
            outer_test_df.iloc[[position]]
            .reset_index(drop=True)
            .drop(columns=['logistic_model'])
            .add_prefix('outer_')
        ],
        axis=1
    )

    final_model_df.to_csv(
        final_model_path(shuffle, outer_fold, subfile_name, tile_model_type),
        index=False
    )

    # Recurrence probability of each outer-test patient from the final
    # model (the same fit as its row in outer_test_df).
    outer_predictions_df = predict_selected_model_patients(
        final_row,
        df_logistic,
        df_train_patients,
        df_test_patients,
        feature_means,
        feature_stds,
        shuffle,
        outer_fold
    )

    outer_predictions_df.to_csv(
        outer_predictions_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        ),
        index=False
    )


def generate_optimal_ecm_inner_model_predictions(
    shuffle,
    outer_fold,
    subfile_name,
    f1_score_thresholds,
    tile_model_type='xgboost'
):
    """
    Generate inner-test patient probabilities from the final model of
    one outer fold.

    The final model is the one chosen by select_final_configuration()
    from the inner-CV selected configurations written by
    run_ecm_patient_level_nested_cv() (run that first). For each inner
    fold the tile model and logistic regression are fitted on the
    inner-training patients and the predictions for the inner-test
    patients are saved (inner_predictions_path), one file per inner
    fold.
    """

    df_logistic = load_logistic_run_key(
        logistic_run_key_path(shuffle, tile_model_type)
    )

    # ============================================================
    # SELECT THE FINAL MODEL (INNER CV ONLY)
    # ============================================================

    inner_selection_df = pd.read_csv(
        inner_selection_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        )
    )

    _, final_row = select_final_configuration(
        inner_selection_df,
        f1_score_thresholds
    )

    # ============================================================
    # INNER FOLDS
    # ============================================================

    df_outer_train, _, rfe_model, tile_model = prepare_outer_fold(
        shuffle,
        outer_fold,
        tile_model_type
    )

    inner_fold_assignments = assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    for inner_fold in range(N_INNER_FOLDS):

        print(f'inner fold {inner_fold}')

        df_train_tiles = df_outer_train[
            inner_fold_assignments != inner_fold
        ].reset_index(drop=True)

        df_test_tiles = df_outer_train[
            inner_fold_assignments == inner_fold
        ].reset_index(drop=True)

        df_train_patients, df_test_patients, feature_means, feature_stds = (
            tile_probabilities_to_patient_features(
                tile_model,
                rfe_model,
                df_train_tiles,
                df_test_tiles
            )
        )

        # ========================================================
        # FIT LOGISTIC MODEL, PREDICT AND SAVE
        # ========================================================

        inner_predictions_df = predict_selected_model_patients(
            final_row,
            df_logistic,
            df_train_patients,
            df_test_patients,
            feature_means,
            feature_stds,
            shuffle,
            outer_fold
        )

        inner_predictions_file = inner_predictions_path(
            shuffle, outer_fold, inner_fold, subfile_name, tile_model_type
        )

        print(inner_predictions_file)

        inner_predictions_df.to_csv(
            inner_predictions_file,
            index=False
        )

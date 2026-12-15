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

The logistic grid, inner-CV evaluation, selection rules and outer-test
evaluation are shared with the PSA + T-stage model
(patient_model_common). ecm_patient_output_generator.py runs these
stages.
"""

import itertools
import os

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

import patient_model_common as pmc
import tile_model_fitting as tmf  # noqa: E402  (on sys.path via pmc)


# ================================================================
# SETTINGS
# ================================================================

# Patient-level features aggregated from the tile probabilities.
PATIENT_MODEL_FEATURES = ['mean_prob', 'std_prob', 'max_prob']

DATA_TYPE = 'ecm'


# ================================================================
# PATHS
# ================================================================

# Code:    <...>/model_evaluation/patient_level/
#              ecm_logistic_<model>/shuffle_NNN/
# Outputs: <FEATURE_DIR>/patient_level/ecm_logistic_<model>/shuffle_NNN/

def ecm_task_name(tile_model_type):
    """Name of the ECM task for a given tile model type."""

    return 'ecm_logistic_' + tile_model_type


def ecm_code_dir(shuffle, tile_model_type):
    """Directory for the generated scripts and logistic run key."""

    return (
        pmc.PATIENT_CODE_PARENT_DIR
        + ecm_task_name(tile_model_type)
        + f'/shuffle_{shuffle:03d}/'
    )


def ecm_output_dir(shuffle, tile_model_type):
    """Directory for the ECM results of one shuffle."""

    return (
        pmc.PATIENT_FEATURE_DIR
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
# OUTER FOLD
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

    df_outer_train, df_outer_test = pmc.split_outer_fold(
        tmf.load_recurrence_tiles(),
        shuffle,
        outer_fold
    )

    _, rfe_model, tile_model = tmf.load_best_recurrence_model(
        shuffle,
        outer_fold,
        tile_model_type
    )

    return df_outer_train, df_outer_test, rfe_model, tile_model


# ================================================================
# STAGE 1: GENERATE LOGISTIC RUN SCRIPTS
# ================================================================

def write_logistic_scripts(
    shuffle,
    tile_model_type='xgboost',
    n_outer_folds=5
):
    """
    Write the logistic run key and one script per outer fold and
    grid point for one shuffle (see
    pmc.write_logistic_run_scripts). Each script calls
    run_inner_cv_logistic().

    Returns:
        n_scripts: Number of scripts written.
    """

    return pmc.write_logistic_run_scripts(
        shuffle,
        ecm_code_dir(shuffle, tile_model_type),
        logistic_run_key_path(shuffle, tile_model_type),
        ecm_task_name(tile_model_type),
        'ecm_patient_model_fitting',
        extra_arguments={'tile_model_type': tile_model_type},
        n_outer_folds=n_outer_folds
    )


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

    inner_fold_assignments = pmc.assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    metrics_results = []
    f1_threshold_results = []
    prediction_results = []

    for inner_fold in range(pmc.N_INNER_FOLDS):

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

                f1_frames, metrics_rows, prediction_frames = (
                    pmc.evaluate_inner_test_patients(
                        logistic_model,
                        df_test_patients,
                        combination,
                        inner_fold
                    )
                )

                f1_threshold_results.extend(f1_frames)
                metrics_results.extend(metrics_rows)
                prediction_results.extend(prediction_frames)

    pmc.save_inner_cv_results(
        ecm_output_dir(shuffle, tile_model_type),
        outer_fold,
        run_id,
        DATA_TYPE,
        metrics_results,
        f1_threshold_results,
        prediction_results
    )


# ================================================================
# STAGE 3: COMBINE INNER-CV RESULTS
# ================================================================

def generate_f1_score_csv(
    shuffle,
    tile_model_type='xgboost'
):
    """
    Combine the inner-CV F1 and ROC-AUC results of every outer fold
    and run of one shuffle into a single performance CSV, used for
    model and threshold selection.
    """

    pmc.combine_inner_cv_results(
        ecm_output_dir(shuffle, tile_model_type),
        logistic_run_key_path(shuffle, tile_model_type),
        DATA_TYPE,
        performance_results_path(shuffle, tile_model_type)
    )


# ================================================================
# STAGE 4: SELECTION AND OUTER EVALUATION
# ================================================================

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

    df_logistic = pmc.load_logistic_run_key(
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
    probability_threshold_df = pmc.select_best_probability_threshold(
        performance_results_df,
        f1_score_thresholds
    )

    probability_threshold_df = probability_threshold_df[
        probability_threshold_df['outer_fold'] == outer_fold
    ].copy()

    print('The input probability_threshold_df is given by:')
    print(probability_threshold_df)

    # Tile-count threshold for each combination and tile-count cap.
    inner_selection_df = pmc.select_best_tile_threshold(
        probability_threshold_df,
        f1_score_thresholds
    )

    # ============================================================
    # OUTER-TEST EVALUATION
    # ============================================================

    # One outer-test row per inner-CV selected configuration, in the
    # same order.
    outer_test_df = pmc.evaluate_logistic_model(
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

    position, final_row = pmc.select_final_configuration(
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
    outer_predictions_df = pmc.predict_selected_model_patients(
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

    The final model is the one chosen by pmc.select_final_configuration()
    from the inner-CV selected configurations written by
    run_ecm_patient_level_nested_cv() (run that first). For each inner
    fold the tile model and logistic regression are fitted on the
    inner-training patients and the predictions for the inner-test
    patients are saved (inner_predictions_path), one file per inner
    fold.
    """

    df_logistic = pmc.load_logistic_run_key(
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

    _, final_row = pmc.select_final_configuration(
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

    inner_fold_assignments = pmc.assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    for inner_fold in range(pmc.N_INNER_FOLDS):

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

        inner_predictions_df = pmc.predict_selected_model_patients(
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

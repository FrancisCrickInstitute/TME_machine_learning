"""
PSA + T-stage patient-level recurrence models.

A patient-level logistic regression using pre-treatment PSA
(standardised on the training patients) and T-stage (one-hot T2 and
T3, with T1 as the reference category). Patients with a missing PSA
or T-stage are excluded.

The model uses the same nested cross-validation as the ECM model
(ecm_patient_model_fitting): the same patient folds, logistic grid,
inner-CV evaluation and selection rules (patient_model_common). There
is a single feature set and the tile-count threshold is not tuned.
Two analyses are run for each outer fold:

    zero_threshold  all patients (tile-count threshold 0); sensitivity
                    analysis over the complete cohort
    ecm_threshold   only patients meeting the tile-count threshold
                    selected by the ECM model for the same shuffle and
                    outer fold, giving the same test patients as the
                    ECM model (primary comparison)

Pipeline, for each shuffle (fold assignment folds_random_NNN.csv):

    1. write_logistic_scripts()      write the logistic run key and
                                     one script per grid point
    2. (run the scripts)             each calls run_inner_cv_logistic()
    3. generate_f1_score_csv()       combine the inner-CV results
    4. run_psa_tstage_patient_level_nested_cv()
                                     select using inner CV only, then
                                     evaluate on the outer test fold;
                                     saves, for each analysis, the
                                     outer-test performance, patient
                                     probabilities and odds ratios
    5. generate_optimal_psa_tstage_inner_model_predictions()
                                     inner-test patient probabilities
                                     of the selected model, one file
                                     per inner fold and analysis

Stage 4 needs the ECM results (run_ecm_patient_level_nested_cv) of
the same shuffle. All selection uses inner-CV results only; the outer
test fold is used once, for evaluation.

psa_tstage_output_generator.py runs these stages.
"""

import os

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

import patient_model_common as pmc
import ecm_patient_model_fitting as ecm
import tile_model_fitting as tmf  # noqa: E402  (on sys.path via pmc)


# ================================================================
# SETTINGS
# ================================================================

# Patient-level features. T1 is the reference T-stage category.
PATIENT_MODEL_FEATURES = ['psa', 't2', 't3']

# Features standardised using the training patients.
STANDARDISED_FEATURES = ['psa']

T_STAGE_CATEGORIES = ['T1', 'T2', 'T3']

# Tile-count threshold analyses (see the module docstring).
THRESHOLD_ANALYSES = ['zero_threshold', 'ecm_threshold']

DATA_TYPE = 'psa_tstage'

TASK_NAME = 'psa_tstage_logistic'


# ================================================================
# PATHS
# ================================================================

# Code:    <...>/model_evaluation/patient_level/
#              psa_tstage_logistic/shuffle_NNN/
# Outputs: <FEATURE_DIR>/patient_level/psa_tstage_logistic/shuffle_NNN/

# Baseline clinical data: trial number, pre-treatment PSA (psa_liz)
# and grouped T-stage (Tstage_group).
CLINICAL_DATA_PATH = (
    'Y:/raw_data/clinical/prostate/chiip_cohort/TPSAdata/'
    'baseline_fullchhipcohort_PSATstage.csv'
)


def psa_tstage_code_dir(shuffle):
    """Directory for the generated scripts and logistic run key."""

    return (
        pmc.PATIENT_CODE_PARENT_DIR
        + TASK_NAME
        + f'/shuffle_{shuffle:03d}/'
    )


def psa_tstage_output_dir(shuffle):
    """Directory for the PSA + T-stage results of one shuffle."""

    return (
        pmc.PATIENT_FEATURE_DIR
        + TASK_NAME
        + f'/shuffle_{shuffle:03d}/'
    )


def logistic_run_key_path(shuffle):
    """Path of the logistic-regression run key for one shuffle."""

    return os.path.join(
        psa_tstage_code_dir(shuffle),
        f'{TASK_NAME}_shuffle_{shuffle:03d}_runkey.txt'
    )


def performance_results_path(shuffle):
    """Path of the combined inner-CV performance CSV."""

    return os.path.join(
        psa_tstage_output_dir(shuffle),
        'mean_inner_f1_score_plus_roc_auc_'
        f'all_probability_thresholds_{DATA_TYPE}.csv'
    )


def final_model_path(shuffle, outer_fold, subfile_name, threshold_analysis):
    """Selected model (chosen on inner CV) with its outer-test
    performance."""

    return os.path.join(
        psa_tstage_output_dir(shuffle),
        f'outer_fold_{outer_fold:05d}_final_model_{subfile_name}_'
        f'{threshold_analysis}_inner_cv_selected_outer_test_performance.csv'
    )


def odds_ratios_path(shuffle, outer_fold, subfile_name, threshold_analysis):
    """Coefficients and odds ratios of the selected model, fitted on
    the outer-training patients."""

    return os.path.join(
        psa_tstage_output_dir(shuffle),
        f'outer_fold_{outer_fold:05d}_final_model_{subfile_name}_'
        f'{threshold_analysis}_odds_ratios.csv'
    )


def inner_predictions_path(
    shuffle,
    outer_fold,
    inner_fold,
    subfile_name,
    threshold_analysis
):
    """Inner-test patient probabilities of the selected model for one
    inner fold (read by the PSA + ECM analysis)."""

    return os.path.join(
        psa_tstage_output_dir(shuffle),
        f'outer_fold_{outer_fold:05d}_inner_fold_{inner_fold:05d}_'
        f'{subfile_name}_shuffle_{shuffle:03d}_'
        'selected_model_from_inner_psa_patient_probabilities_'
        f'{threshold_analysis}.csv'
    )


def outer_predictions_path(
    shuffle,
    outer_fold,
    subfile_name,
    threshold_analysis
):
    """Outer-test patient probabilities of the selected model (read by
    the PSA + ECM analysis)."""

    return os.path.join(
        psa_tstage_output_dir(shuffle),
        f'outer_fold_{outer_fold:05d}_'
        f'{subfile_name}_shuffle_{shuffle:03d}_'
        'selected_model_from_inner_psa_patient_probabilities_'
        f'{threshold_analysis}.csv'
    )


# ================================================================
# CLINICAL DATA AND PATIENT FEATURES
# ================================================================

def load_clinical_data(clinical_data_path=CLINICAL_DATA_PATH):
    """
    Load the baseline PSA and T-stage of each patient.

    Returns:
        df_clinical: Columns patient_id (C followed by the six-digit
            trial number, as in the tile data), psa and t_stage.
    """

    df_raw = pd.read_csv(
        clinical_data_path,
        low_memory=False
    )

    return pd.DataFrame({
        'patient_id': (
            df_raw['trialno']
            .astype(str)
            .str.zfill(6)
            .radd('C')
        ),
        'psa': df_raw['psa_liz'],
        't_stage': df_raw['Tstage_group']
    })


def build_patient_features(df_tiles, df_clinical):
    """
    Create one row per patient with tile count, PSA and one-hot
    T-stage (t2, t3; T1 is the reference).

    Patients appear in order of first appearance in df_tiles.
    Patients with a missing PSA, or a T-stage other than T1, T2 or
    T3, are excluded (only their number is reported).

    Returns:
        df_patients: Columns patient_id, gleason, case, n_tiles, psa,
            t2, t3.
    """

    df_patients = (
        df_tiles
        .groupby('patient_id', as_index=False, sort=False)
        .agg(
            gleason=('gleason', 'first'),
            case=('case', 'first'),
            n_tiles=('case', 'size')
        )
        .merge(
            df_clinical,
            on='patient_id',
            how='left',
            validate='one_to_one'
        )
    )

    eligible = (
        df_patients['psa'].notna()
        & df_patients['t_stage'].isin(T_STAGE_CATEGORIES)
    )

    n_excluded = int((~eligible).sum())

    if n_excluded > 0:
        print(
            f'{n_excluded} patient(s) excluded: missing PSA or T-stage'
        )

    df_patients = df_patients[eligible].reset_index(drop=True)

    df_patients['t2'] = (df_patients['t_stage'] == 'T2').astype(int)
    df_patients['t3'] = (df_patients['t_stage'] == 'T3').astype(int)

    return df_patients.drop(columns=['t_stage'])


def patient_features(
    df_train_tiles,
    df_test_tiles,
    df_clinical
):
    """
    Patient features for a training / test split, with PSA
    standardised using the training patients only.

    Returns:
        df_train_patients: Patient features for the training patients.
        df_test_patients: Patient features for the test patients.
        feature_means: Training means of STANDARDISED_FEATURES.
        feature_stds: Training standard deviations.
    """

    df_train_patients = build_patient_features(df_train_tiles, df_clinical)
    df_test_patients = build_patient_features(df_test_tiles, df_clinical)

    feature_means = df_train_patients[STANDARDISED_FEATURES].mean()
    feature_stds = df_train_patients[STANDARDISED_FEATURES].std()

    df_train_patients[STANDARDISED_FEATURES] = (
        df_train_patients[STANDARDISED_FEATURES] - feature_means
    ) / feature_stds

    df_test_patients[STANDARDISED_FEATURES] = (
        df_test_patients[STANDARDISED_FEATURES] - feature_means
    ) / feature_stds

    return df_train_patients, df_test_patients, feature_means, feature_stds


# ================================================================
# STAGE 1: GENERATE LOGISTIC RUN SCRIPTS
# ================================================================

def write_logistic_scripts(
    shuffle,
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
        psa_tstage_code_dir(shuffle),
        logistic_run_key_path(shuffle),
        TASK_NAME,
        'psa_tstage_model_fitting',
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
    l1_ratio
):
    """
    Evaluate one logistic-regression configuration by inner CV
    within one outer fold.

    For each inner fold the logistic regression is fitted on the
    inner-training patients (PSA standardised using those patients)
    and evaluated on the inner-test patients for every tile-count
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

    df_outer_train, _ = pmc.split_outer_fold(
        tmf.load_recurrence_tiles(),
        shuffle,
        outer_fold
    )

    df_clinical = load_clinical_data()

    inner_fold_assignments = pmc.assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    combination = tuple(PATIENT_MODEL_FEATURES)

    metrics_results = []
    f1_threshold_results = []
    prediction_results = []

    for inner_fold in range(pmc.N_INNER_FOLDS):

        print(f'inner fold {inner_fold}')

        df_train_patients, df_test_patients, _, _ = patient_features(
            df_outer_train[inner_fold_assignments != inner_fold],
            df_outer_train[inner_fold_assignments == inner_fold],
            df_clinical
        )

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
        psa_tstage_output_dir(shuffle),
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

def generate_f1_score_csv(shuffle):
    """
    Combine the inner-CV F1 and ROC-AUC results of every outer fold
    and run of one shuffle into a single performance CSV, used for
    model and threshold selection.
    """

    pmc.combine_inner_cv_results(
        psa_tstage_output_dir(shuffle),
        logistic_run_key_path(shuffle),
        DATA_TYPE,
        performance_results_path(shuffle)
    )


# ================================================================
# STAGE 4: SELECTION AND OUTER EVALUATION
# ================================================================

def analysis_tile_count_thresholds(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type='xgboost'
):
    """
    Tile-count threshold of each analysis in THRESHOLD_ANALYSES: 0, and
    the threshold of the final ECM model for this shuffle and outer
    fold (chosen by the ECM inner CV; ecm.final_model_path).
    """

    ecm_final_model_df = pd.read_csv(
        ecm.final_model_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        )
    )

    return {
        'zero_threshold': 0,
        'ecm_threshold': int(
            ecm_final_model_df['inner_tile_count_threshold'].iloc[0]
        )
    }


def select_configuration(
    performance_results_df,
    outer_fold,
    tile_count_threshold,
    f1_score_thresholds
):
    """
    Select the logistic run and classification probability threshold
    for one outer fold at a fixed tile-count threshold, using inner-CV
    results only (the rule of pmc.select_best_probability_threshold).

    Returns:
        selected_df: One-row DataFrame with the selected configuration.
    """

    selected_df = pmc.select_best_probability_threshold(
        performance_results_df[
            (performance_results_df['outer_fold'] == outer_fold)
            & (performance_results_df['tile_count_threshold']
               == tile_count_threshold)
        ],
        f1_score_thresholds
    ).reset_index(drop=True)

    if len(selected_df) != 1:
        raise ValueError(
            f'Outer fold {outer_fold}, tile-count threshold '
            f'{tile_count_threshold}: no inner-CV configuration meets '
            'the selection criteria.'
        )

    return selected_df


def odds_ratios(logistic_model, psa_sd):
    """
    Coefficients and odds ratios of a fitted PSA + T-stage model.

    PSA odds ratios are given per training standard deviation (the
    model scale) and per unit of PSA; T2 and T3 odds ratios are
    relative to T1.
    """

    coefficients = dict(zip(PATIENT_MODEL_FEATURES, logistic_model.coef_[0]))

    coef_psa_per_unit = coefficients['psa'] / psa_sd

    return {
        'psa_sd': psa_sd,
        'intercept': logistic_model.intercept_[0],
        'coef_psa_per_sd': coefficients['psa'],
        'coef_psa_per_unit': coef_psa_per_unit,
        'coef_t2': coefficients['t2'],
        'coef_t3': coefficients['t3'],
        'or_psa_per_sd': np.exp(coefficients['psa']),
        'or_psa_per_unit': np.exp(coef_psa_per_unit),
        'or_t2': np.exp(coefficients['t2']),
        'or_t3': np.exp(coefficients['t3'])
    }


def run_psa_tstage_patient_level_nested_cv(
    shuffle,
    outer_fold,
    subfile_name,
    f1_score_thresholds,
    tile_model_type='xgboost'
):
    """
    Final outer-fold evaluation of the PSA + T-stage model.

    For each analysis (THRESHOLD_ANALYSES), inner CV selects the
    logistic run and probability threshold at the analysis's
    tile-count threshold (select_configuration). The selected model
    is fitted on the outer-training patients (PSA standardised using
    those patients) and measured once on the outer-test patients that
    meet the tile-count threshold.

    Writes, for each analysis:
      - the selected configuration with its outer-test performance
        (final_model_path);
      - its coefficients and odds ratios (odds_ratios_path);
      - the recurrence probability of each outer-test patient
        (outer_predictions_path).

    Needs the ECM final model of the same shuffle and outer fold
    (tile_model_type) for the ecm_threshold analysis.
    """

    df_logistic = pmc.load_logistic_run_key(logistic_run_key_path(shuffle))

    # ============================================================
    # OUTER-FOLD PATIENTS
    # ============================================================

    df_outer_train, df_outer_test = pmc.split_outer_fold(
        tmf.load_recurrence_tiles(),
        shuffle,
        outer_fold
    )

    df_train_patients, df_test_patients, feature_means, feature_stds = (
        patient_features(
            df_outer_train,
            df_outer_test,
            load_clinical_data()
        )
    )

    performance_results_df = pd.read_csv(performance_results_path(shuffle))

    tile_count_thresholds = analysis_tile_count_thresholds(
        shuffle,
        outer_fold,
        subfile_name,
        tile_model_type
    )

    for threshold_analysis in THRESHOLD_ANALYSES:

        # ========================================================
        # SELECTION USING INNER-CV PERFORMANCE ONLY
        # ========================================================

        selected_df = select_configuration(
            performance_results_df,
            outer_fold,
            tile_count_thresholds[threshold_analysis],
            f1_score_thresholds
        )

        # ========================================================
        # OUTER-TEST EVALUATION
        # ========================================================

        outer_test_df = pmc.evaluate_logistic_model(
            selected_df,
            df_logistic,
            df_test_patients,
            df_train_patients,
            shuffle,
            outer_fold
        )

        final_model_df = pd.concat(
            [
                selected_df.add_prefix('inner_'),
                outer_test_df
                .drop(columns=['logistic_model', 'max_tile_count_threshold'])
                .add_prefix('outer_')
            ],
            axis=1
        )

        final_model_df.insert(0, 'threshold_analysis', threshold_analysis)

        final_model_df.to_csv(
            final_model_path(
                shuffle, outer_fold, subfile_name, threshold_analysis
            ),
            index=False
        )

        # ========================================================
        # ODDS RATIOS OF THE MODEL FITTED ON OUTER-TRAINING PATIENTS
        # ========================================================

        logistic_model = outer_test_df['logistic_model'].iloc[0]

        odds_ratios_df = pd.DataFrame([{
            'shuffle': shuffle,
            'fold': outer_fold,
            'threshold_analysis': threshold_analysis,
            'run_name': selected_df['run_name'].iloc[0],
            'tile_count_threshold':
                selected_df['tile_count_threshold'].iloc[0],
            'classification_probability_threshold':
                selected_df['classification_probability_threshold'].iloc[0],
            'n_train_patients': len(df_train_patients),
            'n_test_patients': outer_test_df['n_patients'].iloc[0],
            **odds_ratios(logistic_model, feature_stds['psa']),
            'penalty': logistic_model.penalty,
            'C': logistic_model.C,
            'solver': logistic_model.solver,
            'l1_ratio': logistic_model.l1_ratio
        }])

        print(f'\n{threshold_analysis}:')
        print(odds_ratios_df.T.to_string(header=False))

        odds_ratios_df.to_csv(
            odds_ratios_path(
                shuffle, outer_fold, subfile_name, threshold_analysis
            ),
            index=False
        )

        # ========================================================
        # OUTER-TEST PATIENT PROBABILITIES
        # ========================================================

        outer_predictions_df = pmc.predict_selected_model_patients(
            selected_df.iloc[0],
            df_logistic,
            df_train_patients,
            df_test_patients,
            feature_means,
            feature_stds,
            shuffle,
            outer_fold
        )

        outer_predictions_df['threshold_analysis'] = threshold_analysis

        outer_predictions_df.to_csv(
            outer_predictions_path(
                shuffle, outer_fold, subfile_name, threshold_analysis
            ),
            index=False
        )


def generate_optimal_psa_tstage_inner_model_predictions(
    shuffle,
    outer_fold,
    subfile_name,
    f1_score_thresholds,
    tile_model_type='xgboost'
):
    """
    Generate inner-test patient probabilities from the selected model
    of each analysis for one outer fold.

    The selected model is the one chosen by select_configuration()
    (as in run_psa_tstage_patient_level_nested_cv). For each inner
    fold the logistic regression is fitted on the inner-training
    patients (PSA standardised using those patients) and the
    predictions for the inner-test patients meeting the tile-count
    threshold are saved (inner_predictions_path), one file per inner
    fold and analysis.
    """

    df_logistic = pmc.load_logistic_run_key(logistic_run_key_path(shuffle))

    # ============================================================
    # SELECTED MODEL OF EACH ANALYSIS (INNER CV ONLY)
    # ============================================================

    performance_results_df = pd.read_csv(performance_results_path(shuffle))

    tile_count_thresholds = analysis_tile_count_thresholds(
        shuffle,
        outer_fold,
        subfile_name,
        tile_model_type
    )

    selected_rows = {
        threshold_analysis: select_configuration(
            performance_results_df,
            outer_fold,
            tile_count_thresholds[threshold_analysis],
            f1_score_thresholds
        ).iloc[0]
        for threshold_analysis in THRESHOLD_ANALYSES
    }

    # ============================================================
    # INNER FOLDS
    # ============================================================

    df_outer_train, _ = pmc.split_outer_fold(
        tmf.load_recurrence_tiles(),
        shuffle,
        outer_fold
    )

    df_clinical = load_clinical_data()

    inner_fold_assignments = pmc.assign_inner_folds(
        df_outer_train,
        outer_fold
    )

    for inner_fold in range(pmc.N_INNER_FOLDS):

        print(f'inner fold {inner_fold}')

        df_train_patients, df_test_patients, feature_means, feature_stds = (
            patient_features(
                df_outer_train[inner_fold_assignments != inner_fold],
                df_outer_train[inner_fold_assignments == inner_fold],
                df_clinical
            )
        )

        # ========================================================
        # FIT LOGISTIC MODEL, PREDICT AND SAVE
        # ========================================================

        for threshold_analysis, selected_row in selected_rows.items():

            inner_predictions_df = pmc.predict_selected_model_patients(
                selected_row,
                df_logistic,
                df_train_patients,
                df_test_patients,
                feature_means,
                feature_stds,
                shuffle,
                outer_fold
            )

            inner_predictions_df['threshold_analysis'] = threshold_analysis

            inner_predictions_file = inner_predictions_path(
                shuffle,
                outer_fold,
                inner_fold,
                subfile_name,
                threshold_analysis
            )

            print(inner_predictions_file)

            inner_predictions_df.to_csv(
                inner_predictions_file,
                index=False
            )

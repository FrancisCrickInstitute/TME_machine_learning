"""
Combined ECM and PSA + T-stage patient-level analyses.

Both analyses use the patient probabilities of the selected ECM model
(ecm_patient_model_fitting) and of the PSA + T-stage model restricted
to the ECM-selected tile-count threshold (psa_tstage_model_fitting,
ecm_threshold analysis). For each outer fold the inner-test
(out-of-fold) predictions of the five inner folds are concatenated to
give one set of predictions for the outer-training patients: the
development set. Only patients with both an ECM and a PSA + T-stage
prediction are used.

    ECM probability regions (exploratory; development set only)
        ROC-AUC of each model within the lower, middle and upper
        thirds of the ranked ECM probability
        (evaluate_roc_auc_by_ecm_probability_region).

    ECM gate (combined model)
        The probabilities of each model are converted to ranks within
        the development set. Patients whose ranked ECM probability is
        above the gate boundary are classified by the ECM model, all
        others by the PSA + T-stage model. The boundary is chosen from
        candidate boundaries (GATE_CANDIDATE_BOUNDARIES) using the
        development set only (evaluate_gate_boundaries_inner,
        select_gate_boundary). The selected boundary and the rankers
        are then applied unchanged to the outer-test patients
        (evaluate_gate_outer_fold).

Development-set performance is computed on the pooled predictions of
the five inner folds. Each model classifies a patient as recurrent
when its probability is at least the classification probability
threshold selected for it by inner CV (as in model selection). Ranks
are used only for the gate and the combined model's probability;
single-model metrics use the models' own probabilities.

ecm_psa_tstage_output_generator.py runs these analyses. They need the
ECM and PSA + T-stage results (both output generators' evaluate
stage) for the same shuffles.
"""

import os

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

import patient_model_common as pmc
import ecm_patient_model_fitting as ecm
import psa_tstage_model_fitting as psa


# ================================================================
# SETTINGS
# ================================================================

# PSA + T-stage analysis with the same test patients as the ECM model.
PSA_THRESHOLD_ANALYSIS = 'ecm_threshold'

MODELS = ('psa', 'ecm')

# Candidate gate boundaries on the ranked ECM probability: 75th to
# 99th percentile of the development set, in steps of 1%.
GATE_CANDIDATE_BOUNDARIES = np.round(np.arange(0.75, 1.00, 0.01), 2)

# Minimum non-recurrence F1-scores tried, most stringent first, when
# selecting the gate boundary (as in patient-level model selection).
GATE_F1_SCORE_THRESHOLDS = [0.9, 0.7, 0.5, 0.3, 0.1]

# Ranked ECM probability regions of the exploratory analysis; the
# first region includes 0.
ECM_PROBABILITY_REGIONS = [(0.00, 0.33), (0.33, 0.67), (0.67, 1.00)]

METRIC_NAMES = [
    'roc_auc',
    'f1_recur',
    'f1_nonrecur',
    'precision_recur',
    'recall_recur',
    'precision_nonrecur',
    'recall_nonrecur'
]


# ================================================================
# PATHS
# ================================================================

# Outputs: <FEATURE_DIR>/patient_level/ecm_psa_tstage_<tile_model_type>/
#              shuffle_NNN/

def ecm_psa_task_name(tile_model_type):
    """Task name of the combined analyses for one ECM tile model."""

    return 'ecm_psa_tstage_' + tile_model_type


def ecm_psa_task_dir(tile_model_type):
    """Directory holding the per-shuffle directories and the files
    combining all shuffles."""

    return pmc.PATIENT_FEATURE_DIR + ecm_psa_task_name(tile_model_type) + '/'


def ecm_psa_output_dir(shuffle, tile_model_type):
    """Directory for the combined-analysis results of one shuffle."""

    return ecm_psa_task_dir(tile_model_type) + f'shuffle_{shuffle:03d}/'


def region_roc_auc_path(shuffle, subfile_name, tile_model_type):
    """ROC-AUC of each model by ranked ECM probability region (all
    outer folds of one shuffle)."""

    return os.path.join(
        ecm_psa_output_dir(shuffle, tile_model_type),
        f'{subfile_name}_shuffle_{shuffle:03d}_'
        'inner_roc_auc_by_ecm_probability_region.csv'
    )


def gate_inner_cv_path(shuffle, outer_fold, subfile_name, tile_model_type):
    """Development-set performance of every candidate gate boundary."""

    return os.path.join(
        ecm_psa_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_{subfile_name}_'
        'gate_boundary_inner_cv_performance.csv'
    )


def gate_final_model_path(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type
):
    """Selected gate (chosen on the development set) with its
    outer-test performance."""

    return os.path.join(
        ecm_psa_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_final_model_{subfile_name}_'
        'gate_inner_cv_selected_outer_test_performance.csv'
    )


def gate_outer_predictions_path(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type
):
    """Outer-test patient predictions of the PSA + T-stage, ECM and
    gated models."""

    return os.path.join(
        ecm_psa_output_dir(shuffle, tile_model_type),
        f'outer_fold_{outer_fold:05d}_{subfile_name}_'
        f'shuffle_{shuffle:03d}_gate_outer_test_patient_predictions.csv'
    )


def all_shuffles_path(analysis_name, subfile_name, tile_model_type):
    """Results of one analysis for all shuffles and outer folds."""

    return os.path.join(
        ecm_psa_task_dir(tile_model_type),
        f'{subfile_name}_{analysis_name}_all_shuffles.csv'
    )


# ================================================================
# RANKING
# ================================================================

def fit_probability_ranker(probabilities):
    """
    Fit an empirical ranker: the sorted finite probabilities of the
    development set.

    Raises:
        ValueError: If there are no finite probabilities.
    """

    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities[np.isfinite(probabilities)]

    if len(probabilities) == 0:
        raise ValueError('Cannot fit ranker: no finite probabilities.')

    return np.sort(probabilities)


def apply_probability_ranker(ranker, probabilities):
    """
    Convert probabilities to empirical rank proportions: the
    proportion of development-set probabilities less than or equal
    to each probability (between 0 and 1).
    """

    probabilities = np.asarray(probabilities, dtype=float)

    if len(ranker) == 0:
        raise ValueError('Ranker contains no probabilities.')

    return np.searchsorted(ranker, probabilities, side='right') / len(ranker)


# ================================================================
# PATIENT PREDICTIONS
# ================================================================

def load_model_predictions(predictions_path, model):
    """
    Read one model's patient predictions, keeping patient_id, case,
    the recurrence probability (<model>_probability) and the
    classification probability threshold (<model>_threshold).
    """

    return (
        pd.read_csv(predictions_path)
        [[
            'patient_id',
            'case',
            'recurrence_probability',
            'classification_probability_threshold'
        ]]
        .rename(columns={
            'recurrence_probability': f'{model}_probability',
            'classification_probability_threshold': f'{model}_threshold'
        })
    )


def merge_model_predictions(df_psa, df_ecm):
    """Patients with both a PSA + T-stage and an ECM prediction."""

    return df_psa.merge(
        df_ecm,
        on=['patient_id', 'case'],
        how='inner',
        validate='one_to_one'
    )


def load_inner_predictions(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type
):
    """
    Development set of one outer fold: the inner-test predictions of
    both models, concatenated over the inner folds.
    """

    df_psa = pd.concat(
        [
            load_model_predictions(
                psa.inner_predictions_path(
                    shuffle,
                    outer_fold,
                    inner_fold,
                    subfile_name,
                    PSA_THRESHOLD_ANALYSIS
                ),
                'psa'
            )
            for inner_fold in range(pmc.N_INNER_FOLDS)
        ],
        ignore_index=True
    )

    df_ecm = pd.concat(
        [
            load_model_predictions(
                ecm.inner_predictions_path(
                    shuffle,
                    outer_fold,
                    inner_fold,
                    subfile_name,
                    tile_model_type
                ),
                'ecm'
            )
            for inner_fold in range(pmc.N_INNER_FOLDS)
        ],
        ignore_index=True
    )

    return merge_model_predictions(df_psa, df_ecm)


def load_outer_predictions(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type
):
    """Outer-test predictions of both models for one outer fold."""

    return merge_model_predictions(
        load_model_predictions(
            psa.outer_predictions_path(
                shuffle,
                outer_fold,
                subfile_name,
                PSA_THRESHOLD_ANALYSIS
            ),
            'psa'
        ),
        load_model_predictions(
            ecm.outer_predictions_path(
                shuffle,
                outer_fold,
                subfile_name,
                tile_model_type
            ),
            'ecm'
        )
    )


def classification_thresholds(df_development):
    """
    Classification probability threshold of each model: the one
    selected by inner CV, the same for every development-set patient.
    """

    thresholds = {}

    for model in MODELS:

        values = df_development[f'{model}_threshold'].unique()

        if len(values) != 1:
            raise ValueError(
                f'{model}: expected one classification probability '
                f'threshold in the development set, found {len(values)}.'
            )

        thresholds[model] = float(values[0])

    return thresholds


def add_ranks_and_classes(df, rankers, thresholds):
    """
    Add each model's ranked probability (<model>_ranked_probability)
    and predicted class (<model>_prediction: 1 when the probability is
    at least the model's classification probability threshold).
    """

    df = df.copy()

    for model in MODELS:
        df[f'{model}_ranked_probability'] = apply_probability_ranker(
            rankers[model],
            df[f'{model}_probability']
        )

    for model in MODELS:
        df[f'{model}_prediction'] = (
            df[f'{model}_probability'] >= thresholds[model]
        ).astype(int)

    return df


def development_set(shuffle, outer_fold, subfile_name, tile_model_type):
    """
    Development set of one outer fold with ranks and predicted classes.

    Returns:
        df_development: Merged inner-test predictions.
        rankers: Ranker of each model, fitted on df_development.
        thresholds: Classification probability threshold of each model.
    """

    df_development = load_inner_predictions(
        shuffle,
        outer_fold,
        subfile_name,
        tile_model_type
    )

    rankers = {
        model: fit_probability_ranker(df_development[f'{model}_probability'])
        for model in MODELS
    }

    thresholds = classification_thresholds(df_development)

    df_development = add_ranks_and_classes(df_development, rankers, thresholds)

    return df_development, rankers, thresholds


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(y_true, probability, prediction):
    """
    ROC-AUC (when both classes are present) and class-specific F1,
    precision and recall. All values are NaN when there are no
    patients; undefined precision and recall are 0.
    """

    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    prediction = np.asarray(prediction)

    metrics = {'n': len(y_true)}
    metrics.update({name: np.nan for name in METRIC_NAMES})

    if len(y_true) == 0:
        return metrics

    if len(np.unique(y_true)) == 2:
        metrics['roc_auc'] = roc_auc_score(y_true, probability)

    for label, suffix in [(1, 'recur'), (0, 'nonrecur')]:
        metrics[f'f1_{suffix}'] = f1_score(
            y_true, prediction, pos_label=label, zero_division=0
        )
        metrics[f'precision_{suffix}'] = precision_score(
            y_true, prediction, pos_label=label, zero_division=0
        )
        metrics[f'recall_{suffix}'] = recall_score(
            y_true, prediction, pos_label=label, zero_division=0
        )

    return metrics


def model_metrics(df, patients, model):
    """Metrics of one model (its own probabilities and predicted
    classes) for the selected patients (boolean Series)."""

    return calculate_metrics(
        df.loc[patients, 'case'],
        df.loc[patients, f'{model}_probability'],
        df.loc[patients, f'{model}_prediction']
    )


def ratio(numerator, denominator):
    """numerator / denominator, or NaN if undefined."""

    if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
        return np.nan

    return numerator / denominator


# ================================================================
# ECM PROBABILITY REGIONS (EXPLORATORY)
# ================================================================

def evaluate_roc_auc_by_ecm_probability_region(
    shuffle,
    subfile_name,
    tile_model_type='xgboost',
    n_outer_folds=5
):
    """
    Compare the ROC-AUC of the ECM and PSA + T-stage models within
    ranked ECM probability regions (ECM_PROBABILITY_REGIONS), using
    the development set of each outer fold only.

    Saves one CSV per shuffle (region_roc_auc_path); delta is the ECM
    ROC-AUC minus the PSA + T-stage ROC-AUC.
    """

    rows = []

    for outer_fold in range(n_outer_folds):

        df_development, _, _ = development_set(
            shuffle,
            outer_fold,
            subfile_name,
            tile_model_type
        )

        ecm_rank = df_development['ecm_ranked_probability']

        for lower_bound, upper_bound in ECM_PROBABILITY_REGIONS:

            in_region = ecm_rank <= upper_bound

            if lower_bound > 0:
                in_region &= ecm_rank > lower_bound

            region = df_development[in_region]

            if region['case'].nunique() == 2:
                ecm_roc_auc = roc_auc_score(
                    region['case'], region['ecm_probability']
                )
                psa_roc_auc = roc_auc_score(
                    region['case'], region['psa_probability']
                )
            else:
                ecm_roc_auc = psa_roc_auc = np.nan

            rows.append({
                'shuffle': shuffle,
                'outer_fold': outer_fold,
                'n_patients': len(df_development),
                'n_region_patients': len(region),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'midpoint': (lower_bound + upper_bound) / 2,
                'ecm_roc_auc': ecm_roc_auc,
                'psa_roc_auc': psa_roc_auc,
                'delta': ecm_roc_auc - psa_roc_auc
            })

    region_df = pd.DataFrame(rows)

    os.makedirs(ecm_psa_output_dir(shuffle, tile_model_type), exist_ok=True)

    region_df.to_csv(
        region_roc_auc_path(shuffle, subfile_name, tile_model_type),
        index=False
    )

    return region_df


# ================================================================
# ECM GATE
# ================================================================

def apply_gate(df, gate_boundary):
    """
    Combine the two models: the ECM model for patients whose ranked
    ECM probability is above gate_boundary (use_ecm = 1), the
    PSA + T-stage model for all others. The combined probability is
    the ranked probability of the model used.
    """

    df = df.copy()

    use_ecm = df['ecm_ranked_probability'] > gate_boundary

    df['use_ecm'] = use_ecm.astype(int)

    df['combined_probability'] = np.where(
        use_ecm,
        df['ecm_ranked_probability'],
        df['psa_ranked_probability']
    )

    df['combined_prediction'] = np.where(
        use_ecm,
        df['ecm_prediction'],
        df['psa_prediction']
    )

    return df


def gate_composition(df):
    """Number of patients and recurrence rate on each side of the
    gate (df from apply_gate)."""

    y = df['case'].to_numpy()
    use_ecm = df['use_ecm'].to_numpy() == 1

    n_patients = len(df)
    n_ecm = int(use_ecm.sum())
    n_psa = n_patients - n_ecm

    n_ecm_recur = int(((y == 1) & use_ecm).sum())
    n_psa_recur = int(((y == 1) & ~use_ecm).sum())

    overall_recurrence_rate = ratio(int((y == 1).sum()), n_patients)
    ecm_recurrence_rate = ratio(n_ecm_recur, n_ecm)
    psa_recurrence_rate = ratio(n_psa_recur, n_psa)

    return {
        'n_patients': n_patients,
        'n_ecm': n_ecm,
        'n_psa': n_psa,
        'ecm_fraction': ratio(n_ecm, n_patients),
        'psa_fraction': ratio(n_psa, n_patients),
        'n_ecm_recur': n_ecm_recur,
        'n_ecm_nonrecur': n_ecm - n_ecm_recur,
        'n_psa_recur': n_psa_recur,
        'n_psa_nonrecur': n_psa - n_psa_recur,
        'overall_recurrence_rate': overall_recurrence_rate,
        'ecm_recurrence_rate': ecm_recurrence_rate,
        'psa_recurrence_rate': psa_recurrence_rate,
        'ecm_recurrence_enrichment':
            ratio(ecm_recurrence_rate, overall_recurrence_rate),
        'psa_recurrence_enrichment':
            ratio(psa_recurrence_rate, overall_recurrence_rate),
        'ecm_vs_psa_recurrence_rate_difference':
            ecm_recurrence_rate - psa_recurrence_rate,
        'ecm_vs_psa_recurrence_rate_ratio':
            ratio(ecm_recurrence_rate, psa_recurrence_rate)
    }


def evaluate_gate_boundaries_inner(
    shuffle,
    outer_fold,
    subfile_name,
    tile_model_type='xgboost'
):
    """
    Development-set performance of the gated model for every candidate
    boundary (GATE_CANDIDATE_BOUNDARIES) of one outer fold.

    Saves one row per candidate boundary (gate_inner_cv_path): gate
    composition, combined-model ROC-AUC and F1-scores, and each
    model's performance on its side of the gate.
    """

    df_development, _, thresholds = development_set(
        shuffle,
        outer_fold,
        subfile_name,
        tile_model_type
    )

    rows = []

    for candidate_boundary in GATE_CANDIDATE_BOUNDARIES:

        df_gate = apply_gate(df_development, candidate_boundary)

        use_ecm = df_gate['use_ecm'] == 1

        combined = calculate_metrics(
            df_gate['case'],
            df_gate['combined_probability'],
            df_gate['combined_prediction']
        )

        ecm_side = model_metrics(df_gate, use_ecm, 'ecm')
        psa_side = model_metrics(df_gate, ~use_ecm, 'psa')

        rows.append({
            'candidate_boundary': candidate_boundary,
            **gate_composition(df_gate),
            'roc_auc': combined['roc_auc'],
            'f1_score_recur': combined['f1_recur'],
            'f1_score_nonrecur': combined['f1_nonrecur'],
            'ecm_region_roc_auc': ecm_side['roc_auc'],
            'ecm_region_f1_recur': ecm_side['f1_recur'],
            'ecm_region_f1_nonrecur': ecm_side['f1_nonrecur'],
            'psa_region_roc_auc': psa_side['roc_auc'],
            'psa_region_f1_recur': psa_side['f1_recur'],
            'psa_region_f1_nonrecur': psa_side['f1_nonrecur']
        })

    gate_inner_df = pd.DataFrame(rows)

    os.makedirs(ecm_psa_output_dir(shuffle, tile_model_type), exist_ok=True)

    gate_inner_df.to_csv(
        gate_inner_cv_path(shuffle, outer_fold, subfile_name, tile_model_type),
        index=False
    )

    print(
        f'shuffle {shuffle}, outer fold {outer_fold}: '
        f'PSA threshold {thresholds["psa"]:.2f}, '
        f'ECM threshold {thresholds["ecm"]:.2f}'
    )

    return gate_inner_df


def select_gate_boundary(
    gate_inner_df,
    f1_score_thresholds=GATE_F1_SCORE_THRESHOLDS
):
    """
    Select the gate boundary from the development-set results, with
    the patient-level selection rule: recurrence F1 >= non-recurrence
    F1; the most stringent feasible minimum non-recurrence F1; highest
    recurrence F1; then highest ROC-AUC. Remaining ties go to the
    boundary closest to their median (the lower one if two are
    equally close).

    Returns:
        selected_row: The selected row of gate_inner_df.
    """

    df = gate_inner_df[
        gate_inner_df['f1_score_recur'] >= gate_inner_df['f1_score_nonrecur']
    ]

    for f1_score_lower in f1_score_thresholds:

        df_lower = df[df['f1_score_nonrecur'] >= f1_score_lower]

        if len(df_lower) == 0:
            continue

        df_lower = df_lower[
            df_lower['f1_score_recur'] == df_lower['f1_score_recur'].max()
        ]

        df_lower = df_lower[
            df_lower['roc_auc'] == df_lower['roc_auc'].max()
        ].copy()

        df_lower['distance_to_median'] = (
            df_lower['candidate_boundary']
            - df_lower['candidate_boundary'].median()
        ).abs()

        return (
            df_lower
            .sort_values(['distance_to_median', 'candidate_boundary'])
            .drop(columns=['distance_to_median'])
            .iloc[0]
        )

    raise ValueError('No candidate gate boundary meets the selection rule.')


def evaluate_gate_outer_fold(
    shuffle,
    outer_fold,
    subfile_name,
    f1_score_thresholds=GATE_F1_SCORE_THRESHOLDS,
    tile_model_type='xgboost'
):
    """
    Evaluate the gated model of one outer fold on its outer-test
    patients.

    The gate boundary is selected from the development-set results
    (evaluate_gate_boundaries_inner must have been run); the rankers
    and classification thresholds come from the development set. The
    outer test is used once.

    Saves:
      - the selected gate and its outer-test performance, for the
        PSA + T-stage, ECM and gated models overall and on each side
        of the gate (gate_final_model_path); inner_ columns give the
        development-set performance of the selected boundary;
      - the outer-test patient predictions (gate_outer_predictions_path).

    Returns:
        final_model_df: One-row DataFrame saved to gate_final_model_path.
    """

    # ============================================================
    # SELECTION USING THE DEVELOPMENT SET ONLY
    # ============================================================

    selected_row = select_gate_boundary(
        pd.read_csv(
            gate_inner_cv_path(
                shuffle, outer_fold, subfile_name, tile_model_type
            )
        ),
        f1_score_thresholds
    )

    gate_boundary = float(selected_row['candidate_boundary'])

    _, rankers, thresholds = development_set(
        shuffle,
        outer_fold,
        subfile_name,
        tile_model_type
    )

    # ============================================================
    # OUTER-TEST EVALUATION
    # ============================================================

    df_outer = apply_gate(
        add_ranks_and_classes(
            load_outer_predictions(
                shuffle, outer_fold, subfile_name, tile_model_type
            ),
            rankers,
            thresholds
        ),
        gate_boundary
    )

    use_ecm = df_outer['use_ecm'] == 1
    everyone = pd.Series(True, index=df_outer.index)

    metric_groups = {
        'psa': model_metrics(df_outer, everyone, 'psa'),
        'ecm': model_metrics(df_outer, everyone, 'ecm'),
        'combined': calculate_metrics(
            df_outer['case'],
            df_outer['combined_probability'],
            df_outer['combined_prediction']
        ),
        'psa_in_psa': model_metrics(df_outer, ~use_ecm, 'psa'),
        'ecm_in_ecm': model_metrics(df_outer, use_ecm, 'ecm'),
        'psa_in_ecm': model_metrics(df_outer, use_ecm, 'psa'),
        'ecm_in_psa': model_metrics(df_outer, ~use_ecm, 'ecm')
    }

    result = {
        'shuffle': shuffle,
        'outer_fold': outer_fold,
        'gate_boundary': gate_boundary,
        'psa_probability_threshold': thresholds['psa'],
        'ecm_probability_threshold': thresholds['ecm'],
        **gate_composition(df_outer)
    }

    for group_name, group_metrics in metric_groups.items():
        for metric_name in METRIC_NAMES:
            result[f'{group_name}_{metric_name}'] = group_metrics[metric_name]

    final_model_df = pd.concat(
        [
            pd.DataFrame([result]),
            pd.DataFrame([selected_row.drop(labels=['candidate_boundary'])])
            .add_prefix('inner_')
            .reset_index(drop=True)
        ],
        axis=1
    )

    final_model_df.to_csv(
        gate_final_model_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        ),
        index=False
    )

    df_outer.to_csv(
        gate_outer_predictions_path(
            shuffle, outer_fold, subfile_name, tile_model_type
        ),
        index=False
    )

    return final_model_df


# ================================================================
# ALL SHUFFLES
# ================================================================

def combine_shuffles(paths, analysis_name, subfile_name, tile_model_type):
    """Concatenate per-shuffle or per-fold result files into one CSV
    (all_shuffles_path)."""

    combined_df = pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True
    )

    combined_df.to_csv(
        all_shuffles_path(analysis_name, subfile_name, tile_model_type),
        index=False
    )

    return combined_df

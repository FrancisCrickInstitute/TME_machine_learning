"""
Run the combined ECM and PSA + T-stage analyses.

Usage:
    python ecm_psa_tstage_output_generator.py regions
        Exploratory analysis: ROC-AUC of the ECM and PSA + T-stage
        models by ranked ECM probability region (development sets
        only).

    python ecm_psa_tstage_output_generator.py gate
        ECM gate: evaluate the candidate gate boundaries on the
        development set of each outer fold, select the boundary and
        evaluate the gated model on the outer-test patients.

Both stages need the ECM (ecm_patient_output_generator.py evaluate)
and PSA + T-stage (psa_tstage_output_generator.py evaluate) results
for the same shuffles. Each stage also writes one file combining all
shuffles.
"""

import sys

import ecm_psa_tstage_model_fitting as ecm_psa


# ============================================================
# SETTINGS
# ============================================================

# Tile model of the ECM analysis.
tile_model_type = 'xgboost'

shuffles = range(20, 50)
n_outer_folds = 5

subfile_name = 'f1_score_increment_20'


# ============================================================
# STAGES
# ============================================================

stages = ('regions', 'gate')

if len(sys.argv) != 2 or sys.argv[1] not in stages:
    sys.exit(__doc__)

stage = sys.argv[1]

if stage == 'regions':

    for shuffle in shuffles:

        print(f'shuffle {shuffle}')

        ecm_psa.evaluate_roc_auc_by_ecm_probability_region(
            shuffle,
            subfile_name,
            tile_model_type=tile_model_type,
            n_outer_folds=n_outer_folds
        )

    ecm_psa.combine_shuffles(
        [
            ecm_psa.region_roc_auc_path(
                shuffle, subfile_name, tile_model_type
            )
            for shuffle in shuffles
        ],
        'inner_roc_auc_by_ecm_probability_region',
        subfile_name,
        tile_model_type
    )

else:

    for shuffle in shuffles:
        for outer_fold in range(n_outer_folds):

            # Candidate boundaries on the development set.
            ecm_psa.evaluate_gate_boundaries_inner(
                shuffle,
                outer_fold,
                subfile_name,
                tile_model_type=tile_model_type
            )

            # Selected boundary on the outer-test patients.
            ecm_psa.evaluate_gate_outer_fold(
                shuffle,
                outer_fold,
                subfile_name,
                tile_model_type=tile_model_type
            )

    ecm_psa.combine_shuffles(
        [
            ecm_psa.gate_final_model_path(
                shuffle, outer_fold, subfile_name, tile_model_type
            )
            for shuffle in shuffles
            for outer_fold in range(n_outer_folds)
        ],
        'gate_outer_test_performance',
        subfile_name,
        tile_model_type
    )

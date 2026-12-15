"""
Run the stages of the PSA + T-stage patient-level pipeline.

Usage:
    python psa_tstage_output_generator.py scripts
        Write the logistic run key and run scripts for every shuffle.
        Then run the generated scripts (e.g. as cluster jobs).

    python psa_tstage_output_generator.py collate
        Combine the inner-CV results of every shuffle (needs all
        generated scripts to have finished).

    python psa_tstage_output_generator.py evaluate
        Select models using inner CV only, evaluate them on the outer
        test folds (with odds ratios), and write the inner-test
        predictions of each fold's selected models.

The evaluate stage needs the ECM results (ecm_patient_output_generator.py
evaluate) for the same shuffles, which give the ECM-selected tile-count
threshold.
"""

import sys

import numpy as np

import psa_tstage_model_fitting as psa


# ============================================================
# SETTINGS
# ============================================================

# Tile model of the ECM analysis whose tile-count threshold is used.
ecm_tile_model_type = 'xgboost'

shuffles = range(20, 50)
n_outer_folds = 5

subfile_name = 'f1_score_increment_20'
f1_score_thresholds = np.linspace(0.9, 0.1, 5)


# ============================================================
# STAGES
# ============================================================

stages = ('scripts', 'collate', 'evaluate')

if len(sys.argv) != 2 or sys.argv[1] not in stages:
    sys.exit(__doc__)

stage = sys.argv[1]

for shuffle in shuffles:

    print(f'\n{"=" * 60}')
    print(f'SHUFFLE {shuffle}')
    print(f'{"=" * 60}\n')

    if stage == 'scripts':

        n_scripts = psa.write_logistic_scripts(
            shuffle,
            n_outer_folds=n_outer_folds
        )

        print(
            f'Wrote {n_scripts} scripts to '
            f'{psa.psa_tstage_code_dir(shuffle)}'
        )

    elif stage == 'collate':

        psa.generate_f1_score_csv(shuffle)

    else:

        for outer_fold in range(n_outer_folds):

            # Inner-CV selection, outer-test performance, odds ratios
            # and outer-test patient probabilities.
            psa.run_psa_tstage_patient_level_nested_cv(
                shuffle,
                outer_fold,
                subfile_name,
                f1_score_thresholds,
                tile_model_type=ecm_tile_model_type
            )

            # Inner-CV predictions of the selected models.
            psa.generate_optimal_psa_tstage_inner_model_predictions(
                shuffle,
                outer_fold,
                subfile_name,
                f1_score_thresholds,
                tile_model_type=ecm_tile_model_type
            )

"""
Run the stages of the ECM patient-level pipeline.

Usage:
    python ecm_patient_output_generator.py scripts
        Write the logistic run key and run scripts for every shuffle.
        Then run the generated scripts (e.g. as cluster jobs).

    python ecm_patient_output_generator.py collate
        Combine the inner-CV results of every shuffle (needs all
        generated scripts to have finished).

    python ecm_patient_output_generator.py evaluate
        Select models using inner CV only, evaluate them on the outer
        test folds, and write the inner-test predictions of each
        fold's final model.

Requires the tile-level recurrence models (recur_vs_nonrecur_<model>)
to have been run for the same shuffles.
"""

import sys

import numpy as np

import ecm_patient_model_fitting as ecm


# ============================================================
# SETTINGS
# ============================================================

tile_model_type = 'xgboost'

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

        n_scripts = ecm.write_logistic_scripts(
            shuffle,
            tile_model_type=tile_model_type,
            n_outer_folds=n_outer_folds
        )

        print(
            f'Wrote {n_scripts} scripts to '
            f'{ecm.ecm_code_dir(shuffle, tile_model_type)}'
        )

    elif stage == 'collate':

        ecm.generate_f1_score_csv(
            shuffle,
            tile_model_type=tile_model_type
        )

    else:

        for outer_fold in range(n_outer_folds):

            # Inner-CV selection and outer-test performance; writes the
            # inner-CV selected configurations used below.
            ecm.run_ecm_patient_level_nested_cv(
                shuffle,
                outer_fold,
                subfile_name,
                f1_score_thresholds,
                tile_model_type=tile_model_type
            )

            # Inner-CV predictions of the final (inner-CV chosen) model.
            ecm.generate_optimal_ecm_inner_model_predictions(
                shuffle,
                outer_fold,
                subfile_name,
                f1_score_thresholds,
                tile_model_type=tile_model_type
            )

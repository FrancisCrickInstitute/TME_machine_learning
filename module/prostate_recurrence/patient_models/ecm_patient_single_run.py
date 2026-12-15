"""
Example: one inner-CV logistic run, as a generated run script does.

Useful for testing a single configuration interactively before
generating and submitting all of them.
"""

import ecm_patient_model_fitting as ecm


ecm.run_inner_cv_logistic(
    shuffle=20,
    outer_fold=0,
    run_id=0,
    penalty='l1',
    C=0.0001,
    solver='liblinear',
    l1_ratio=None,
    tile_model_type='xgboost'
)

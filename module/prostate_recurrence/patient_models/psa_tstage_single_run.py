"""
Example: one inner-CV logistic run, as a generated run script does.

Useful for testing a single configuration interactively before
generating and submitting all of them.
"""

import psa_tstage_model_fitting as psa


psa.run_inner_cv_logistic(
    shuffle=20,
    outer_fold=0,
    run_id=0,
    penalty='l1',
    C=0.0001,
    solver='liblinear',
    l1_ratio=None
)

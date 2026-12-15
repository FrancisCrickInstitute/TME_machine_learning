
# ============================================================
# IMPORTS
# ============================================================

import os
import itertools
import numpy as np


# ============================================================
# GENERATOR PATHS AND SETTINGS
# ============================================================

# Directory to which the generated run scripts and run key are written.
# tile_model_fitting.py (CODE_PARENT_DIR) reads the run key from here.
code_dir = (
    "Y:/codebase/module/prostate_recurrence/model_evaluation/"
    "tile_level/gleason_7_10_vs_90_tumour_xgboost/"
)

os.makedirs(code_dir, exist_ok=True)

# Directory containing this generator, tile_model_fitting.py and the
# fold-assignment CSVs. Generated scripts add it to sys.path.
module_dir = os.path.dirname(
    os.path.abspath(__file__)
).replace(os.sep, '/')

# Number of predefined outer cross-validation folds.
n_outer_folds = 5

# The run key records the parameters used to generate each run script.
run_key_path = os.path.join(
    code_dir,
    "gleason_7_10_vs_90_tumour_xgboost_runkey.txt"
)

# Start a fresh run key every time the generator runs. Appending to an
# existing key would leave stale rows from earlier grids, which
# tile_model_fitting.load_run_key() would then reject as duplicates.
open(run_key_path, "w").close()


# ============================================================
# OUTER FOLD INDICES
# ============================================================

# Generate one run of every parameter combination for each outer fold.
outer_fold_indices = np.arange(n_outer_folds)


# ============================================================
# XGBOOST PARAMETER GRID
# ============================================================

# Define the values to be tested for each XGBoost parameter.
n_estimators_grid = [100, 200]
max_depth_grid = [3, 5, 7]
learning_rate_grid = [0.05, 0.1]
subsample_grid = [0.7, 0.85, 1.0]
colsample_bytree_grid = [0.7, 0.85, 1.0]
gamma_grid = [0, 0.5, 1, 5]
scale_pos_weight_grid = [1.8, 2.3, 2.8]
min_child_weight_grid = [1, 5, 10]


# ============================================================
# GENERATE ALL PARAMETER COMBINATIONS
# ============================================================

# Create the complete parameter grid once, before iterating
# over the outer folds.
xgb_parameter_grid = list(
    itertools.product(
        n_estimators_grid,
        max_depth_grid,
        learning_rate_grid,
        subsample_grid,
        colsample_bytree_grid,
        gamma_grid,
        scale_pos_weight_grid,
        min_child_weight_grid,
    )
)

print(
    f"Number of parameter combinations: "
    f"{len(xgb_parameter_grid)}"
)


# ============================================================
# GENERATE RUN FILES
# ============================================================

# Generate a separate set of run scripts for each outer fold.
for outer_fold in outer_fold_indices:

    # Reset the run index for each outer fold.
    run_index = 0

    # Prefix used to name the generated Python scripts.
    run_file_prefix = (
        "gleason_7_10_vs_90_tumour_xgboost_fold_"
        f"{outer_fold:05d}_run_"
    )

    for (
        n_estimators,
        max_depth,
        learning_rate,
        subsample,
        colsample_bytree,
        gamma,
        scale_pos_weight,
        min_child_weight,
    ) in xgb_parameter_grid:

        # ----------------------------------------------------
        # WRITE RUN INFORMATION TO KEY FILE
        # ----------------------------------------------------

        # Create a unique identifier for this outer-fold/run combination.
        run_id = (
            f"Fold_{outer_fold:05d}_Run_{run_index:05d}"
        )

        # Store the outer fold and all XGBoost hyperparameters.
        # The order should remain consistent with the expected run-key format.
        run_parameter_string = (
            f"{outer_fold} "
            f"{n_estimators} "
            f"{max_depth} "
            f"{learning_rate:.6f} "
            f"{subsample:.6f} "
            f"{colsample_bytree:.6f} "
            f"{gamma:.6f} "
            f"{scale_pos_weight:.6f} "
            f"{min_child_weight}\n"
        )

        # Append the run identifier and parameters to the run key.
        with open(run_key_path, "a") as f:
            f.write(f"{run_id} {run_parameter_string}")

        # ----------------------------------------------------
        # CREATE PYTHON RUN FILE
        # ----------------------------------------------------

        # Construct the filename for this particular run.
        run_script_path = os.path.join(
            code_dir,
            run_file_prefix + f"{run_index:05d}.py"
        )

        # The generated script contains the data preparation,
        # fold selection, model configuration and RFECV execution.
        #
        # Parameters defined in the generator are inserted into
        # this template.
        run_script = f'''# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import pandas as pd
import numpy as np

from xgboost import XGBClassifier

# Make tile_model_fitting importable from wherever this script runs.
sys.path.insert(0, {module_dir!r})

import tile_model_fitting as tmf


# ============================================================
# PATHS
# ============================================================

# Directory containing the extracted tile-level feature data.
feature_data_dir = (
    'Y:/processed_data/feature_engineering/clinical/prostate/'
    'chiip_cohort/slide_20X/feature_analysis/'
)


# Directory in which RFECV results and associated outputs are saved.
model_output_dir = (
    'Y:/processed_data/feature_engineering/clinical/prostate/'
    'chiip_cohort/slide_20X/feature_analysis/tile_level/'
    'gleason_7_10_vs_90_tumour_xgboost/'
)


# ============================================================
# PARAMETERS
# ============================================================

# RFECV feature-selection settings.
rfecv_steps = 10

# Minimum tissue proportion required for tile selection.
min_tissue_proportion = 0.7

# Tumour-proportion thresholds used to select the two groups.
lower_tumour_proportion = 0.1
upper_tumour_proportion = 0.9


# ============================================================
# LOAD AND FILTER FEATURE DATA
# ============================================================

# Load the original tile-level feature dataset.
feature_data_path = (
    feature_data_dir
    + 'normalised_gleason_tumour_feature_df.csv'
)

feature_df = pd.read_csv(
    feature_data_path,
    low_memory=False
)

# Retain tiles meeting the minimum tissue threshold.
feature_df = feature_df[
    feature_df['tissue_proportion'] >= min_tissue_proportion
]

# Retain tiles with either low or high tumour proportion.
# Intermediate tumour proportions are excluded.
feature_df = feature_df[
    (
        feature_df['tumour_proportion']
        >= upper_tumour_proportion
    )
    |
    (
        feature_df['tumour_proportion']
        <= lower_tumour_proportion
    )
]

# Restrict the analysis to the two original Gleason 7 categories.
feature_df = feature_df[
    (feature_df['gleason'] == 1)
    | (feature_df['gleason'] == 2)
]

# Reset the index to provide a clean, sequential row index.
feature_df = feature_df.reset_index(drop=True)


# ============================================================
# CREATE CLINICAL SCORE
# ============================================================

# Assign a score to each combination of Gleason category
# and recurrence status.
#
# The ordering of the conditions determines the score:
#   0: Gleason 1, recurrence case
#   1: Gleason 2, recurrence case
#   2: Gleason 1, control
#   3: Gleason 2, control
#
# The score is used to order patients during stratification.
clinical_score_conditions = [
    (feature_df['gleason'] == 1) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 1) & (feature_df['case'] == 0.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 0.0),
]

clinical_score_values = range(0, 4)

feature_df['clinical_score'] = np.select(
    clinical_score_conditions,
    clinical_score_values
)


# ============================================================
# BINARISE TUMOUR PROPORTION
# ============================================================

# Convert the tumour-proportion target into a binary variable:
#   0: tumour proportion <= 0.1
#   1: tumour proportion >= 0.9
#
# Intermediate values have already been excluded above.
feature_df.loc[
    feature_df['tumour_proportion'] <= lower_tumour_proportion,
    'tumour_proportion'
] = 0

feature_df.loc[
    feature_df['tumour_proportion'] >= upper_tumour_proportion,
    'tumour_proportion'
] = 1


# ============================================================
# CREATE PATIENT-LEVEL STRATIFICATION DATA
# ============================================================

# Identify the patients represented in the filtered feature data.
patient_ids = feature_df['patient_id'].unique()

patient_stratification_records = []

# Create one record per patient, containing their Gleason category,
# recurrence status, clinical score and total number of tiles.
for patient_id in patient_ids:

    patient_tiles_df = feature_df[
        feature_df['patient_id'] == patient_id
    ]

    gleason = patient_tiles_df['gleason'].unique()[0]
    case = patient_tiles_df['case'].unique()[0]
    clinical_score = patient_tiles_df['clinical_score'].unique()[0]
    n_tiles = len(patient_tiles_df)

    patient_stratification_records.append({{
        "patient_id": patient_id,
        "gleason": gleason,
        "case": case,
        "clinical_score": clinical_score,
        "total_tiles": n_tiles,
    }})

patient_stratification_df = pd.DataFrame(
    patient_stratification_records
)

# Order patients by clinical score and then descending tile count.
# Retain the original reset_index() behaviour.
patient_stratification_df = (
    patient_stratification_df
    .sort_values(
        by=['clinical_score', 'total_tiles'],
        ascending=[True, False]
    )
    .copy()
    .reset_index()
)


# ============================================================
# OUTER FOLD
# ============================================================

# Specify the predefined outer-fold assignment file.
folds_csv_path = os.path.join(
    tmf.FOLDS_DIR,
    'outer_folds_data.csv'
)

# Assign patients and their associated tiles to the predefined
# outer cross-validation folds.
_, _, outer_fold_assignments = tmf.patient_tile_stratifier(
    patient_stratification_df,
    feature_df,
    folds_csv_path
)


# ============================================================
# CREATE OUTER-FOLD TRAINING DATA
# ============================================================

# Exclude tiles assigned to the current outer fold.
training_tiles_df = feature_df[
    outer_fold_assignments != {outer_fold}
]

training_tiles_df = training_tiles_df.reset_index(drop=True)


# ============================================================
# CREATE INNER-FOLD PATIENT STRATIFICATION DATA
# ============================================================

# Recalculate patient-level summaries using only the
# current outer-fold training data.
training_patient_ids = training_tiles_df['patient_id'].unique()

training_patient_stratification_records = []

for patient_id in training_patient_ids:

    patient_tiles_df = training_tiles_df[
        training_tiles_df['patient_id'] == patient_id
    ]

    gleason = patient_tiles_df['gleason'].unique()[0]
    case = patient_tiles_df['case'].unique()[0]
    clinical_score = patient_tiles_df['clinical_score'].unique()[0]
    n_tiles = len(patient_tiles_df)

    training_patient_stratification_records.append({{
        "patient_id": patient_id,
        "gleason": gleason,
        "case": case,
        "clinical_score": clinical_score,
        "total_tiles": n_tiles,
    }})

training_patient_stratification_df = pd.DataFrame(
    training_patient_stratification_records
)

# Apply the same ordering used for the outer-fold
# patient stratification data.
training_patient_stratification_df = (
    training_patient_stratification_df
    .sort_values(
        by=['clinical_score', 'total_tiles'],
        ascending=[True, False]
    )
    .copy()
    .reset_index()
)


# ============================================================
# INNER FOLD
# ============================================================

# Specify the inner-fold definition file associated with this
# outer fold. RFECV uses this file within the training data.
folds_csv_path = os.path.join(
    tmf.FOLDS_DIR,
    'inner_folds_{outer_fold}_data.csv'
)


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

# Separate the model features (X_train) from the binary target
# variable (y_train).
#
# Remove identifiers, spatial information, Gleason category,
# recurrence status and other variables that should not be
# used as model predictors.
X_train = training_tiles_df.drop(
    [
        'patient_id',
        'slide_id',
        'area',
        'decision',
        'case',
        'scene',
        'tile',
        'quadrant',
        'gleason',
        'clinical_score',
        'tissue_proportion',
        'tumour_proportion',
    ],
    axis=1
).copy()

# Binary target:
#   0 = low tumour proportion
#   1 = high tumour proportion
y_train = training_tiles_df['tumour_proportion']


# ============================================================
# XGBOOST MODEL
# ============================================================

# Configure XGBoost using the parameter combination selected
# by the generator for this run.
xgb_model = XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    use_label_encoder=False,
    n_jobs=-1,
    random_state=8,
    n_estimators={n_estimators},
    max_depth={max_depth},
    learning_rate={learning_rate},
    subsample={subsample},
    colsample_bytree={colsample_bytree},
    gamma={gamma},
    scale_pos_weight={scale_pos_weight},
    min_child_weight={min_child_weight},
)


# ============================================================
# SCORING
# ============================================================

# Use ROC AUC as the scoring metric for RFECV.
# The built-in 'roc_auc' scorer uses the model's continuous
# prediction scores rather than class predictions.
roc_auc_scorer = 'roc_auc'


# ============================================================
# OUTPUT FILE NAME
# ============================================================

# Include the outer-fold index and run index in the output prefix.

output_prefix = (
    'normal_vs_tumour_xgboost_'
    + 'outer_fold_test_'
    + str({outer_fold}).zfill(5)
    + '_run_'
    + str({run_index}).zfill(5)
    + '_'
)



# ============================================================
# RFECV
# ============================================================

# Run recursive feature elimination with cross-validation.
#
# RFECV receives:
#   - the outer-fold training tiles;
#   - the corresponding patient-level stratification dataframe;
#   - the inner-fold definition file;
#   - the training features and binary tumour-proportion target;
#   - the configured XGBoost model;
#   - the ROC AUC scoring function.
tmf.rfecv(
    output_dir=model_output_dir,
    df_train_tiles=training_tiles_df,
    df_strat=training_patient_stratification_df,
    folds_csv_file=folds_csv_path,
    X_train=X_train,
    y_train=y_train,
    tile_model=xgb_model,
    save_prefix=output_prefix,
    steps=rfecv_steps,
    scorer=roc_auc_scorer
)
'''

        # Write the generated Python script to disk.
        with open(run_script_path, "w") as f:
            f.write(run_script)

        # Increment the run index before generating the next
        # parameter combination for this outer fold.
        run_index += 1

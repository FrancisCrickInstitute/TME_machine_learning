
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
    "tile_level/recur_vs_nonrecur_xgboost/"
)

os.makedirs(code_dir, exist_ok=True)

# Directory containing this generator, tile_model_fitting.py and the
# fold-assignment CSVs. Generated scripts add it to sys.path.
module_dir = os.path.dirname(
    os.path.abspath(__file__)
).replace(os.sep, '/')



# Number of outer cross-validation folds.
n_outer_folds = 5

# Number of shuffle iterations.
# The shuffle indices below run from 20 to 49 inclusive.
n_shuffles = 30


# The run key records the parameters used to generate each run script.
# Each entry can subsequently be used to identify the model configuration.
run_key_path = os.path.join(
    code_dir,
    "recur_vs_nonrecur_xgboost.txt"
)

# Start a fresh run key every time the generator runs. Appending to an
# existing key would leave stale rows from earlier grids, which
# tile_model_fitting.load_run_key() would then reject as duplicates.
open(run_key_path, "w").close()


# ============================================================
# OUTER FOLDS AND shuffleS
# ============================================================

# Generate the outer-fold and shuffle indices.
outer_fold_indices = np.arange(n_outer_folds)
shuffle_indices = np.arange(20, 20 + n_shuffles)


# ============================================================
# XGBOOST PARAMETER GRID
# ============================================================

# Define the XGBoost hyperparameter values to evaluate.
# Every possible combination is generated for each shuffle
# and outer-fold combination.
n_estimators_grid = [100, 200]
max_depth_grid = [3, 5, 7]
learning_rate_grid = [0.05, 0.1]
subsample_grid = [0.7, 1.0]
colsample_bytree_grid = [0.7, 1.0]
gamma_grid = [0, 1]
scale_pos_weight_grid = [1.0]
min_child_weight_grid = [1, 5, 10]


# ============================================================
# GENERATE RUN FILES
# ============================================================

# Generate a separate set of model runs for each shuffle
# and outer-fold combination.
for shuffle in shuffle_indices:

    # Name of the predefined outer-fold assignment file
    # associated with this shuffle.
    shuffle_fold_filename = (
        f"folds_random_{str(shuffle).zfill(3)}"
    )

    for outer_fold in outer_fold_indices:

        # Reset the run index for each shuffle/outer-fold pair.
        run_index = 0

        # Construct the prefix for the generated Python scripts.
        # Both the shuffle and outer fold are included in the name.
        run_file_prefix = (
            "recur_vs_nonrecur_xgboost_shuffle_"
            + str(shuffle).zfill(3)
            + "_fold_"
            + str(outer_fold).zfill(5)
            + "_run_"
        )

        # Generate every combination of XGBoost parameters.
        # The ordering matches the original parameter grid:
        # n_estimators, max_depth, learning_rate, subsample,
        # colsample_bytree, gamma, scale_pos_weight,
        # then min_child_weight.
        xgboost_parameter_grid = itertools.product(
            n_estimators_grid,
            max_depth_grid,
            learning_rate_grid,
            subsample_grid,
            colsample_bytree_grid,
            gamma_grid,
            scale_pos_weight_grid,
            min_child_weight_grid
        )

        for (
            n_estimators,
            max_depth,
            learning_rate,
            subsample,
            colsample_bytree,
            gamma,
            scale_pos_weight,
            min_child_weight
        ) in xgboost_parameter_grid:


            # ------------------------------------------------
            # WRITE RUN INFORMATION TO KEY FILE
            # ------------------------------------------------

            # Identify the current shuffle/outer-fold/run combination.
            # Including the shuffle ensures that run IDs are unique
            # across all shuffle iterations.
            run_id = (
                f"shuffle_{shuffle:03d}_"
                f"Fold_{outer_fold:05d}_"
                f"Run_{run_index:05d}"
            )

            # Record the shuffle, outer fold and XGBoost
            # hyperparameters used for this run.
            run_parameter_string = (
                f"{shuffle} "
                f"{outer_fold} "
                f"{n_estimators} "
                f"{max_depth} "
                f"{learning_rate} "
                f"{subsample} "
                f"{colsample_bytree} "
                f"{gamma} "
                f"{scale_pos_weight} "
                f"{min_child_weight} "
                "\n"
            )

            with open(run_key_path, "a") as f:
                f.write(f"{run_id} {run_parameter_string}")


            # ------------------------------------------------
            # CREATE PYTHON RUN FILE
            # ------------------------------------------------

            # Construct the full path for this generated run script.
            run_script_path = os.path.join(
                code_dir,
                f'shuffle_{shuffle:03d}',
                run_file_prefix + f"{run_index:05d}.py"
            )

            # Generate the complete Python script for this
            # shuffle, outer fold and parameter combination.
            #
            # Generator-level values such as shuffle, outer_fold
            # and the model hyperparameters are inserted here.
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



model_output_dir = (
    'Y:/processed_data/feature_engineering/clinical/prostate/'
    'chiip_cohort/slide_20X/feature_analysis/tile_level/'
    'recur_vs_nonrecur_xgboost/'
    'shuffle_{shuffle:03d}/'
)

# Create the model output directory before RFECV saves its results.
os.makedirs(model_output_dir, exist_ok=True)



# Directory containing the tile-level feature data.
feature_data_dir = (
    "Y:/processed_data/feature_engineering/clinical/prostate/"
    "chiip_cohort/slide_20X/feature_analysis/"
)



# ============================================================
# PARAMETERS
# ============================================================

# RFECV feature-selection settings.
rfecv_steps = 10

# Minimum tissue and tumour proportions required for tile selection.
min_tumour_proportion = 0.7
min_tissue_proportion = 0.7


# ============================================================
# LOAD AND FILTER FEATURE DATA
# ============================================================

# Load the feature dataset containing the Gleason 7 tiles.
feature_data_path = (
    feature_data_dir
    + 'normalised_recur_feature_df.csv'
)

feature_df = pd.read_csv(
    feature_data_path,
    low_memory=False
)

# Retain tiles meeting the minimum tissue and tumour thresholds.
feature_df = feature_df[
    feature_df['tissue_proportion'] >= min_tissue_proportion
]

feature_df = feature_df[
    feature_df['tumour_proportion'] >= min_tumour_proportion
]

# Restrict the analysis to the two original Gleason 7 categories.
feature_df = feature_df[
    (feature_df['gleason'] == 1)
    | (feature_df['gleason'] == 2)
]

feature_df = feature_df.reset_index(drop=True)

print(feature_df.head())


# ============================================================
# CREATE CLINICAL SCORE
# ============================================================

# Assign a score to each combination of original Gleason category
# and recurrence status.
#
# The ordering of the conditions determines the score:
#   0: Gleason 1, recurrence case
#   1: Gleason 2, recurrence case
#   2: Gleason 1, control
#   3: Gleason 2, control
#
# This score is used to order patients when constructing
# the patient-level stratification data.
clinical_score_conditions = [
    (feature_df['gleason'] == 1) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 1) & (feature_df['case'] == 0.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 0.0)
]

clinical_score_values = range(0, 4)

feature_df['clinical_score'] = np.select(
    clinical_score_conditions,
    clinical_score_values
)


# ============================================================
# CREATE PATIENT-LEVEL STRATIFICATION DATA
# ============================================================

# Identify the patients represented in the filtered feature data.
patient_ids = feature_df['patient_id'].unique()

patient_stratification_records = []

# Create one record per patient, containing their Gleason category,
# recurrence status, clinical score and total number of tiles.
# These records are used to construct the outer cross-validation folds.
for patient_id in patient_ids:

    patient_tiles_df = feature_df[
        feature_df['patient_id'] == patient_id
    ]

    gleason = patient_tiles_df['gleason'].unique()[0]
    case = patient_tiles_df['case'].unique()[0]
    clinical_score = patient_tiles_df['clinical_score'].unique()[0]
    n_tiles = len(patient_tiles_df)

    patient_stratification_records.append({{
        'patient_id': patient_id,
        'gleason': gleason,
        'case': case,
        'clinical_score': clinical_score,
        'total_tiles': n_tiles
    }})

patient_stratification_df = pd.DataFrame(
    patient_stratification_records
)

# Order patients by clinical score and then by descending
# tile count. Retain the original reset_index() behaviour.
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

# Identify the predefined outer-fold assignment file for this
# shuffle iteration.
folds_csv_path = os.path.join(
    tmf.FOLDS_DIR,
    '{shuffle_fold_filename}.csv'
)

# Assign patients and their associated tiles to the predefined
# outer cross-validation folds.
# Only the array assigning each tile to an outer fold is needed.
_, _, outer_fold_assignments = tmf.patient_tile_stratifier(
    patient_stratification_df,
    feature_df,
    folds_csv_path
)


# ============================================================
# CREATE OUTER-FOLD TRAINING DATA
# ============================================================

# Select the training data for the current outer fold.
# All tiles assigned to the current outer fold are excluded,
# leaving that fold available for outer-fold testing.
training_tiles_df = feature_df[
    outer_fold_assignments != {outer_fold}
]

training_tiles_df = training_tiles_df.reset_index(drop=True)


# ============================================================
# CREATE INNER-FOLD PATIENT STRATIFICATION DATA
# ============================================================

# Recalculate the patient-level summaries using only the
# current outer-fold training data.
#
# This ensures that the inner-fold stratification data do not
# include patients belonging to the outer-fold test set.
training_patient_ids = training_tiles_df['patient_id'].unique()

training_patient_stratification_records = []

for patient_id in training_patient_ids:

    patient_tiles_df = training_tiles_df[
        training_tiles_df['patient_id'] == patient_id
    ]

    gleason = patient_tiles_df['gleason'].unique()[0]
    case = patient_tiles_df['case'].unique()[0]
    clinical_score = patient_tiles_df['clinical_score'].unique()[0]

    # Retain the original calculation using the full filtered
    # feature dataframe rather than the outer-fold training data.
    n_tiles = len(
        feature_df[feature_df['patient_id'] == patient_id].case
    )

    training_patient_stratification_records.append({{
        'patient_id': patient_id,
        'gleason': gleason,
        'case': case,
        'clinical_score': clinical_score,
        'total_tiles': n_tiles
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
# outer fold. RFECV uses this file for feature selection within
# the outer-fold training data.
folds_csv_path = os.path.join(
    tmf.FOLDS_DIR,
    'inner_folds_{outer_fold}_data.csv'
)


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

# Separate the model features (X_train) from the target variable
# (y_train).
#
# Remove identifiers, spatial information and other variables
# that should not be used as model predictors.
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
        'clinical_score',
        'tissue_proportion',
        'tumour_proportion'
    ],
    axis=1
).copy()

# Binary target:
#   1 = recurrence case
#   0 = control
y_train = training_tiles_df['case']


# ============================================================
# XGBOOST MODEL
# ============================================================

# Configure XGBoost using the parameter combination
# selected by the generator for this run.
xg_classifier = XGBClassifier(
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
    min_child_weight={min_child_weight}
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

# Include the shuffle index, outer fold,
# and run index in the output prefix.
#
# This makes the results identifiable by the specific
# shuffle/fold/parameter combination.

output_prefix = (
    'recur_vs_nonrecur_xgboost_'
    + 'shuffle_'
    + str({shuffle})
    + '_outer_fold_test_'
    + str({outer_fold}).zfill(5)
    + '_run_'
    + str({run_index}).zfill(5)
    + '_'
)


print(X_train)


# ============================================================
# RFECV
# ============================================================

# Run recursive feature elimination with cross-validation.
#
# RFECV receives:
#   - the outer-fold training tiles;
#   - the corresponding patient-level stratification dataframe;
#   - the inner-fold definition file;
#   - the training features and recurrence target;
#   - the configured XGBoost model;
#   - the ROC AUC scoring function.
#
# Results are saved using the output directory and prefix above.
tmf.rfecv(
    output_dir=model_output_dir,
    df_train_tiles=training_tiles_df,
    df_strat=training_patient_stratification_df,
    folds_csv_file=folds_csv_path,
    X_train=X_train,
    y_train=y_train,
    tile_model=xg_classifier,
    save_prefix=output_prefix,
    steps=rfecv_steps,
    scorer=roc_auc_scorer
)
'''

            # Create the directory for this shuffle's generated run scripts.
            os.makedirs(os.path.dirname(run_script_path), exist_ok=True)

            # Write the generated Python script to disk.
            with open(run_script_path, "w") as f:
                f.write(run_script)

            # Move to the next parameter combination.
            run_index += 1

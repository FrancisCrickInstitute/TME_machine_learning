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
    "tile_level/gleason_3_vs_4_rf/"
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
# Each entry can subsequently be used to identify the model configuration.
run_key_path = os.path.join(
    code_dir,
    "gleason_3_vs_4_rf_runkey.txt"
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
# RANDOM FOREST PARAMETER GRID
# ============================================================

# Define the values to be tested for each Random Forest parameter.
# The Cartesian product below generates every possible combination.
n_estimators_grid = [100, 200]
max_depth_grid = [5, 20, 50]
min_samples_split_grid = [20, 50, 100, 200]
min_samples_leaf_grid = [5, 10, 20, 50]
max_features_grid = [0.05, 0.1, "sqrt", "log2"]


# ============================================================
# GENERATE RUN FILES
# ============================================================

# Generate a separate set of run scripts for each outer fold.
for outer_fold in outer_fold_indices:

    # Reset the run index for each outer fold.
    run_index = 0

    # Prefix used to name the generated Python scripts.
    # The outer fold is included so that scripts from different folds
    # can be distinguished easily.
    run_file_prefix = (
        "gleason_3_vs_4_rf_fold_"
        f"{outer_fold:05d}_run_"
    )

    # Generate all combinations of the Random Forest parameters.
    # The order matches the nested-loop ordering:
    # n_estimators, max_depth, min_samples_split,
    # min_samples_leaf, then max_features.
    rf_parameter_grid = itertools.product(
        n_estimators_grid,
        max_depth_grid,
        min_samples_split_grid,
        min_samples_leaf_grid,
        max_features_grid
    )

    for (
        n_estimators,
        max_depth,
        min_samples_split,
        min_samples_leaf,
        max_features
    ) in rf_parameter_grid:

        # ----------------------------------------------------
        # WRITE RUN INFORMATION TO KEY FILE
        # ----------------------------------------------------

        # Create a unique identifier for this outer-fold/run combination.
        run_id = (
            f"Fold_{outer_fold:05d}_Run_{run_index:05d}"
        )

        # Store the outer fold and all model hyperparameters.
        # The order of these values should remain consistent with
        # the expected run-key format.
        run_parameter_string = (
            f"{outer_fold} "
            f"{n_estimators} "
            f"{max_depth} "
            f"{min_samples_split} "
            f"{min_samples_leaf} "
            f"{max_features}\n"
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
        # Parameters defined in the generator (for example,
        # outer_fold and n_estimators) are inserted into this template.
        run_script = f'''# ============================================================
# IMPORTS
# ============================================================

import os
import sys
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier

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

# Directory containing the Gleason annotation CSV files.
gleason_annotation_dir = (
    'Y:/processed_data/pre_processed_data/clinical/prostate/'
    'chiip_cohort/overlay_tissue_tumour_gleason_annotations/'
)



# Directory in which RFECV results and associated outputs are saved.
model_output_dir = (
    'Y:/processed_data/feature_engineering/clinical/prostate/'
    'chiip_cohort/slide_20X/feature_analysis/tile_level/'
    'gleason_3_vs_4_rf/'
)


# ============================================================
# PARAMETERS
# ============================================================

# RFECV feature-selection settings.
rfecv_steps = 10

# Minimum proportions used to select tiles with sufficient
# tissue and tumour content.
min_tumour_proportion = 0.7
min_tissue_proportion = 0.7


# ============================================================
# LOAD FEATURE DATA
# ============================================================

# Load the tile-level feature dataset used for the analysis.
feature_data_path = (
    feature_data_dir
    + 'normalised_gleason_tumour_feature_df.csv'
)

feature_df = pd.read_csv(
    feature_data_path,
    low_memory=False
)

# Reset the index to provide a clean, sequential row index.
feature_df = feature_df.reset_index(drop=True)


# ============================================================
# CREATE CLINICAL SCORE
# ============================================================

# Assign a score to each combination of Gleason category and
# recurrence status. The ordering of the conditions determines
# the resulting score:
#
#   Scores 0-3: cases, Gleason categories 0-3
#   Scores 4-7: controls, Gleason categories 0-3
#
# This score is subsequently used to order patients when
# constructing the patient-level stratification data.
clinical_score_conditions = [
    (feature_df['gleason'] == 0) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 1) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 3) & (feature_df['case'] == 1.0),
    (feature_df['gleason'] == 0) & (feature_df['case'] == 0.0),
    (feature_df['gleason'] == 1) & (feature_df['case'] == 0.0),
    (feature_df['gleason'] == 2) & (feature_df['case'] == 0.0),
    (feature_df['gleason'] == 3) & (feature_df['case'] == 0.0),
]

clinical_score_values = range(0, 8)

feature_df['clinical_score'] = np.select(
    clinical_score_conditions,
    clinical_score_values
)


# ============================================================
# SELECT GLEASON 6-8 TILES
# ============================================================

# Select tiles classified as Gleason 6-8 in the original dataset.
# Only tiles exceeding the specified tissue and tumour thresholds
# are retained.
#
# The original Gleason categories are recoded into binary indicators:
#   gleason == 3 -> Gleason 4
#   gleason == 0 -> Gleason 3
gleason_6_8_tiles_df = feature_df[
    (feature_df['tissue_proportion'] > min_tissue_proportion)
    & (feature_df['tumour_proportion'] > min_tumour_proportion)
    & (
        (feature_df['gleason'] == 0)
        | (feature_df['gleason'] == 3)
    )
].copy()

gleason_6_8_tiles_df['gleason_4'] = (
    gleason_6_8_tiles_df['gleason'] == 3
).astype(int)

gleason_6_8_tiles_df['gleason_3'] = (
    gleason_6_8_tiles_df['gleason'] == 0
).astype(int)


# ============================================================
# SELECT GLEASON 7 TILES
# ============================================================

# Select the original Gleason 7 tiles.
# As above, retain only tiles with sufficient tissue and tumour
# proportions. Their final Gleason 3/4 classification is determined
# later using the more detailed annotation data.
gleason_7_tiles_df = feature_df[
    (feature_df['tissue_proportion'] > min_tissue_proportion)
    & (feature_df['tumour_proportion'] > min_tumour_proportion)
    & (
        (feature_df['gleason'] == 1)
        | (feature_df['gleason'] == 2)
    )
].copy()


# ============================================================
# LOAD GLEASON ANNOTATION DATA
# ============================================================

# Identify all annotation CSV files ending in '_1000.csv'.
# These files provide the detailed Gleason 3 and Gleason 4
# annotation proportions used to classify the Gleason 7 tiles.
annotation_csv_files = [
    os.path.join(gleason_annotation_dir, f)
    for f in os.listdir(gleason_annotation_dir)
    if f.endswith('_1000.csv')
]

# Read each annotation file and combine them into one dataframe.
annotation_dfs = []

for annotation_file_path in annotation_csv_files:

    print(f"Loading: {{annotation_file_path}}")

    annotation_df = pd.read_csv(annotation_file_path)

    annotation_dfs.append(annotation_df)

combined_annotation_df = pd.concat(
    annotation_dfs,
    ignore_index=True
)


# ============================================================
# PREPARE GLEASON SCORING DATA
# ============================================================

# Rename the annotation columns to shorter, more convenient names.
combined_annotation_df.rename(
    columns={{
        'tumour_gleason4_fraction_of_tissue_area':
            'gleason_4_proportion',
        'tumour_gleason3_fraction_of_tissue_area':
            'gleason_3_proportion',
    }},
    inplace=True
)

# Retain annotations with sufficient tissue content and where
# either the Gleason 3 or Gleason 4 tumour proportion exceeds
# the specified threshold.
gleason_scoring_tiles_df = combined_annotation_df[
    (combined_annotation_df['tissue_fraction_of_tile_area'] > min_tissue_proportion)
    & (
        (combined_annotation_df['gleason_4_proportion'] > min_tumour_proportion)
        | (combined_annotation_df['gleason_3_proportion'] > min_tumour_proportion)
    )
].copy()


# ============================================================
# MERGE GLEASON 7 WITH ANNOTATION DATA
# ============================================================

# Match the Gleason 7 feature data to the detailed annotation data
# using the slide, scene, tile and quadrant identifiers.
#
# An inner merge retains only tiles present in both datasets.
# Suffixes distinguish columns originating from the two dataframes.
merged_gleason_7_df = gleason_7_tiles_df.merge(
    gleason_scoring_tiles_df,
    on=['slide_id', 'scene', 'tile', 'quadrant'],
    suffixes=('_df7', '_df_scoring'),
    how='inner'
)

# Remove annotation and spatial columns that are not required
# for the subsequent model fitting.
merged_gleason_7_df.drop(
    columns=[
        'tumour_total_fraction_of_tissue_area',
        'tumour_other_fraction_of_tissue_area',
        'tissue_fraction_of_tile_area',
        'row',
        'col',
        'quadrant_row',
        'quadrant_col',
    ],
    inplace=True
)

# Convert the Gleason 3 and Gleason 4 annotation proportions
# into binary tile-level classifications.
merged_gleason_7_df['gleason_4'] = np.round(
    merged_gleason_7_df['gleason_4_proportion']
)

merged_gleason_7_df['gleason_3'] = np.round(
    merged_gleason_7_df['gleason_3_proportion']
)

# The binary classifications are retained; the original
# continuous annotation proportions are no longer required.
merged_gleason_7_df.drop(
    columns=[
        'gleason_4_proportion',
        'gleason_3_proportion',
    ],
    inplace=True
)


# ============================================================
# COMBINE GLEASON GROUPS
# ============================================================

# Combine the reclassified Gleason 7 tiles with the Gleason 6-8
# tiles that were already assigned a Gleason 3/4 classification.
combined_gleason_tiles_df = pd.concat(
    [merged_gleason_7_df, gleason_6_8_tiles_df],
    ignore_index=True
)

# Remove columns that are not needed for model fitting.
# gleason_3 is dropped because gleason_4 is used as the binary
# target variable; the two classifications are complementary.
combined_gleason_tiles_df.drop(
    columns=[
        'area',
        'decision',
        'gleason_3',
    ],
    inplace=True
)


# ============================================================
# CREATE PATIENT-LEVEL STRATIFICATION DATA
# ============================================================

# Identify the patients represented in the combined tile dataset.
patient_ids = combined_gleason_tiles_df['patient_id'].unique()

patient_stratification_records = []

# Create one record per patient, summarising the number and
# composition of their tiles. These records are used to construct
# the predefined outer cross-validation folds.
for patient_id in patient_ids:

    patient_tiles_df = combined_gleason_tiles_df[
        combined_gleason_tiles_df['patient_id'] == patient_id
    ]

    n_tiles = len(patient_tiles_df)

    # Each patient is assigned a single clinical score.
    clinical_score = (
        patient_tiles_df['clinical_score'].unique()[0]
    )

    # Count the number of Gleason 4 tiles for this patient.
    n_gleason_4_tiles = np.sum(
        patient_tiles_df['gleason_4']
    )

    # The remaining tiles are classified as Gleason 3.
    n_gleason_3_tiles = n_tiles - n_gleason_4_tiles

    patient_stratification_records.append({{
        "patient_id": patient_id,
        "total_tiles": n_tiles,
        "total_gleason_4": n_gleason_4_tiles,
        "total_gleason_3": n_gleason_3_tiles,
        "proportion_3": n_gleason_3_tiles / n_tiles,
        "clinical_score": clinical_score,
    }})

patient_stratification_df = pd.DataFrame(
    patient_stratification_records
)

# Order patients by clinical score, then by the number of
# Gleason 3 tiles and total tile count.
#
# This ordering is retained from the original stratification
# workflow and is passed to tmf.patient_tile_stratifier().
patient_stratification_df = (
    patient_stratification_df
    .copy()
    .sort_values(
        by=[
            'clinical_score',
            'total_gleason_3',
            'total_tiles',
        ],
        ascending=[True, False, False]
    )
    .reset_index()
)


# ============================================================
# OUTER FOLD
# ============================================================

# Generate the predefined outer-fold assignments at patient level.
# Only the array assigning each tile to an outer fold is needed.
folds_csv_path = os.path.join(
    tmf.FOLDS_DIR,
    'outer_folds_data.csv'
)

_, _, outer_fold_assignments = tmf.patient_tile_stratifier(
    patient_stratification_df,
    combined_gleason_tiles_df,
    folds_csv_path
)


# ============================================================
# CREATE OUTER-FOLD TRAINING DATA
# ============================================================

# Select the training portion for the current outer fold.
# All tiles assigned to the current outer fold are excluded.
# The held-out fold is therefore reserved for outer-fold testing.
training_tiles_df = combined_gleason_tiles_df.copy()

training_tiles_df = training_tiles_df[
    outer_fold_assignments != {outer_fold}
]

training_tiles_df = training_tiles_df.reset_index(drop=True)


# ============================================================
# CREATE INNER-FOLD PATIENT STRATIFICATION DATA
# ============================================================

# Recalculate the patient-level summaries using only the
# current outer-fold training data.
#
# These summaries are used by RFECV to construct the inner
# cross-validation folds without including outer-fold test patients.
training_patient_ids = training_tiles_df['patient_id'].unique()

training_patient_stratification_records = []

for patient_id in training_patient_ids:

    patient_tiles_df = training_tiles_df[
        training_tiles_df['patient_id'] == patient_id
    ]

    n_tiles = len(patient_tiles_df)

    clinical_score = (
        patient_tiles_df['clinical_score'].unique()[0]
    )

    n_gleason_4_tiles = np.sum(
        patient_tiles_df['gleason_4']
    )

    n_gleason_3_tiles = n_tiles - n_gleason_4_tiles

    training_patient_stratification_records.append({{
        "patient_id": patient_id,
        "total_tiles": n_tiles,
        "total_gleason_4": n_gleason_4_tiles,
        "total_gleason_3": n_gleason_3_tiles,
        "proportion_3": n_gleason_3_tiles / n_tiles,
        "clinical_score": clinical_score,
    }})

training_patient_stratification_df = pd.DataFrame(
    training_patient_stratification_records
)

# Apply the same patient ordering used for the outer-fold
# stratification data.
training_patient_stratification_df = (
    training_patient_stratification_df
    .copy()
    .sort_values(
        by=[
            'clinical_score',
            'total_gleason_3',
            'total_tiles',
        ],
        ascending=[True, False, False]
    )
    .reset_index()
)


# ============================================================
# INNER FOLD
# ============================================================

# Specify the inner-fold definition file for this outer fold.
# RFECV uses this file when performing feature selection within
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
# Remove identifiers, clinical variables and the target column
# so that they cannot be used as model predictors.
X_train = training_tiles_df.drop(
    [
        'patient_id',
        'slide_id',
        'gleason',
        'case',
        'scene',
        'tile',
        'quadrant',
        'tissue_proportion',
        'tumour_proportion',
        'clinical_score',
        'gleason_4',
    ],
    axis=1,
).copy()

# Binary target:
#   0 = Gleason 3
#   1 = Gleason 4
y_train = training_tiles_df['gleason_4']


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

# Configure the Random Forest using the parameter combination
# selected by the generator for this run.
#
# Balanced class weights compensate for differences in the
# number of Gleason 3 and Gleason 4 training tiles.
rf_model = RandomForestClassifier(
    n_estimators={n_estimators},
    max_depth={max_depth},
    min_samples_split={min_samples_split},
    min_samples_leaf={min_samples_leaf},
    max_features={repr(max_features)},
    class_weight='balanced',
    random_state=8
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

# Include the outer fold and run index in the output prefix
# so that results from different parameter combinations and
# outer folds can be distinguished.
output_prefix = (
    'gleason_3_vs_4_rf_'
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
#   - the training features and binary target;
#   - the configured Random Forest model;
#   - the ROC AUC scoring function.
#
# The selected features and associated model outputs are saved
# using the output directory and prefix specified above.
tmf.rfecv(
    output_dir=model_output_dir,
    df_train_tiles=training_tiles_df,
    df_strat=training_patient_stratification_df,
    folds_csv_file=folds_csv_path,
    X_train=X_train,
    y_train=y_train,
    tile_model=rf_model,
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

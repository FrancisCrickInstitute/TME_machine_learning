import os
import re
import pickle
from glob import glob

import numpy as np
import pandas as pd
import shap

from xgboost import XGBClassifier

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import roc_auc_score


# ================================================================
# SHARED PATHS
# ================================================================

# Directory containing this module. The predefined fold-assignment
# CSVs (outer_folds_data.csv, inner_folds_<n>_data.csv and
# folds_random_<nnn>.csv) live alongside it, and the generated
# RFECV scripts add it to sys.path to import this module.
FOLDS_DIR = os.path.dirname(os.path.abspath(__file__))

# Tile-level feature data; per-task RFECV results are written to
# FEATURE_DIR + 'tile_level/<task>/'.
FEATURE_DIR = (
    'Y:/processed_data/feature_engineering/clinical/prostate/'
    'chiip_cohort/slide_20X/feature_analysis/'
)

# Parent of the per-task directories holding the generated RFECV
# scripts and their run keys (see the *_grid_script_generator.py
# files, which must use the same directories).
CODE_PARENT_DIR = (
    'Y:/codebase/module/prostate_recurrence/model_evaluation/'
    'tile_level/'
)

# RFE ranking cut-off used when predicting from a selected model:
# features with ranking_ <= MAX_RANK are kept (1 = the features
# RFECV selected).
MAX_RANK = 1

#remove model_label,tumour_proportion


def rfecv(
    output_dir,
    df_train_tiles,
    df_strat,
    folds_csv_file,
    X_train,
    y_train,
    tile_model,
    save_prefix='',
    steps=50,
    scorer='accuracy'
):
    """
    Perform recursive feature elimination with cross-validation (RFECV)
    using predefined patient-level cross-validation splits.

    Saves the fitted RFECV model and the mean and standard deviation
    of the cross-validation scores.

    Parameters:
        output_dir: Directory in which to save the output files.
        df_train_tiles: Training tile DataFrame containing the
            patient/tile information.
        df_strat: DataFrame used to generate stratified patient-level folds.
        folds_csv_file: CSV file containing the predefined fold assignments.
        X_train: Training feature matrix.
        y_train: Training target labels.
        tile_model: Estimator used for recursive feature elimination.
        save_prefix: Prefix added to the output filenames.
        steps: Number of features removed at each RFE iteration.
        scorer: Scoring metric used to evaluate model performance.

    Returns:
        None.
    """

    # ============================================================
    # GENERATE PREDEFINED CROSS-VALIDATION SPLITS
    # ============================================================

    # Generate patient-level stratified cross-validation splits using
    # the predefined fold assignments from the supplied CSV file.

    _, predefined_splits, _ = patient_tile_stratifier(
        df_strat,
        df_train_tiles,
        folds_csv_file
    )

    # ============================================================
    # RUN RFECV
    # ============================================================

    # Initialise RFECV using the specified estimator, feature removal
    # step size, predefined cross-validation splits and scoring metric.
    # Retain a minimum of 10 features.

    search = RFECV(
        estimator=tile_model,
        step=steps,
        cv=predefined_splits,
        scoring=scorer,
        min_features_to_select=10
    )

    # Fit RFECV on the training data to identify the optimal number
    # of features based on cross-validation performance.

    search.fit(X_train, y_train)

    # ============================================================
    # SAVE RFECV MODEL
    # ============================================================

    # Construct the output filename and save the fitted RFECV object,
    # including the selected features and cross-validation results.

    os.makedirs(output_dir, exist_ok=True)

    subfile_name = save_prefix + 'tile'

    filename = os.path.join(output_dir, subfile_name + '.sav')

    with open(filename, 'wb') as handle:
        pickle.dump(search, handle)

    # ============================================================
    # SAVE CROSS-VALIDATION SCORES
    # ============================================================

    # Extract the mean and standard deviation of the test scores
    # across the predefined cross-validation folds for each
    # number of features evaluated during RFECV.

    df_rfecv_info = pd.DataFrame({
        'Mean_Test_Scores': search.cv_results_['mean_test_score'],
        'Std_Test_Scores': search.cv_results_['std_test_score']
    })

    # Save the cross-validation scores to a CSV file.

    filename = os.path.join(
        output_dir,
        subfile_name + '_mean_test_scores.csv'
    )

    df_rfecv_info.to_csv(filename, index=False)

    # ============================================================
    # PRINT CROSS-VALIDATION FOLD INDICES
    # ============================================================

    # Print the training and test indices for each predefined fold
    # to allow inspection of the cross-validation assignments.

    for i, (train_index, test_index) in enumerate(predefined_splits.split()):
        print(f"Fold {i}:")
        print(f"  Train: index={train_index}")
        print(f"  Test:  index={test_index}")


def patient_tile_stratifier(
    df_strat,
    df_tiles,
    folds_csv_file
):
    """
    Generate predefined patient-level cross-validation splits for
    tile-level data.

    Assigns each tile to the fold allocated to its corresponding patient,
    ensuring that tiles from the same patient remain in the same fold.

    Parameters:
        df_strat: Patient-level DataFrame containing patient IDs.
        df_tiles: Tile-level DataFrame containing patient IDs for each tile.
        folds_csv_file: CSV file containing the predefined fold assignments.

    Returns:
        df_strat: Patient-level DataFrame with an assigned fold column.
        predefined_splits: Scikit-learn PredefinedSplit object.
        predefined_splits_array: Array containing the fold assignment
            for each tile.
    """

    # ============================================================
    # LOAD PREDEFINED PATIENT-LEVEL FOLD ASSIGNMENTS
    # ============================================================

    # Load the predefined fold assignments from the CSV file.
    # Match the number of assignments to the number of patients
    # in the stratification DataFrame.

    folds_df = pd.read_csv(
        folds_csv_file,
        low_memory=False
    )

    folds = list(folds_df.folds)[:len(df_strat)]

    # ============================================================
    # ASSIGN FOLDS TO PATIENTS
    # ============================================================

    # Assign each patient to its predefined cross-validation fold.

    df_strat['fold'] = folds

    # Sort patients by their original index to maintain consistent
    # ordering with the patient-level fold assignments.

    df_strat = df_strat.sort_values(by='index')

    df_strat.reset_index(
        inplace=True,
        drop=True
    )

    df_strat = df_strat.drop(
        'index',
        axis=1
    )

    # ============================================================
    # GENERATE TILE-LEVEL FOLD ASSIGNMENTS
    # ============================================================

    # Create a copy of the tile-level DataFrame and retrieve
    # the unique patient IDs.

    df_tile_strat = df_tiles.copy()

    patient_ids = df_tiles.patient_id.unique()

    # Initialise an array to store the fold assignment for each tile.
    # Each tile will inherit the fold assigned to its corresponding patient.

    predefined_splits_array = np.zeros(len(df_tile_strat))

    # Iterate through patients and assign their predefined fold
    # to all corresponding tiles in the tile-level DataFrame.

    for patient_id in patient_ids:

        tile_indices = list(
            df_tile_strat[
                df_tile_strat.patient_id == patient_id
            ].index
        )

        patient_fold = df_strat[
            df_strat.patient_id == patient_id
        ].fold

        predefined_splits_array[tile_indices] = patient_fold

    # ============================================================
    # GENERATE PREDEFINED CROSS-VALIDATION SPLITS
    # ============================================================

    # Create a PredefinedSplit object using the tile-level fold
    # assignments. Each fold is used once as the validation set,
    # with all remaining folds used for training.

    predefined_splits = PredefinedSplit(
        predefined_splits_array
    )

    return (
        df_strat,
        predefined_splits,
        predefined_splits_array
    )


def select_best_rfecv_model(
    score_csv_paths,
    valid_runs
):
    """
    Select the RFECV run with the highest maximum mean test score.

    Only runs with corresponding entries in the hyperparameter
    run-key DataFrame are considered valid.

    Parameters:
        score_csv_paths: List of RFECV mean test score CSV paths.
        valid_runs: Set of valid run IDs from the hyperparameter
                    run-key DataFrame.

    Returns:
        run_id: Run ID of the selected RFECV model.
        rfe_model: Loaded RFECV model corresponding to that run.
    """

    # ============================================================
    # INITIALISE BEST-RUN SELECTION
    # ============================================================

    best_score = -np.inf
    best_csv_path = None
    best_run_id = None

    # ============================================================
    # EVALUATE CANDIDATE RUNS
    # ============================================================

    for csv_path in sorted(score_csv_paths):

        # Extract run ID from the filename.
        match = re.search(
            r'_run_(\d+)_tile_mean_test_scores\.csv$',
            csv_path
        )

        if match is None:
            continue

        run_id = int(match.group(1))

        # Skip runs without a corresponding hyperparameter entry.
        if run_id not in valid_runs:
            continue

        # Identify the corresponding saved RFECV model.
        sav_file = csv_path.replace(
            '_mean_test_scores.csv',
            '.sav'
        )

        if not os.path.isfile(sav_file):
            continue

        # Load mean test scores.
        df_score = pd.read_csv(
            csv_path,
            low_memory=False
        )

        scores = pd.to_numeric(
            df_score['Mean_Test_Scores'],
            errors='coerce'
        ).dropna()

        if scores.empty:
            continue

        score = scores.max()

        # Retain the highest-scoring candidate.
        # Using >= means ties favour the last candidate.
        if score >= best_score:

            best_score = score
            best_csv_path = csv_path
            best_run_id = run_id

    # ============================================================
    # VALIDATE BEST-RUN SELECTION
    # ============================================================

    if best_csv_path is None:

        raise ValueError(
            "No valid RFECV runs were found. Check the score "
            "CSV files, run-key indices and saved RFECV models."
        )

    # ============================================================
    # LOAD BEST RFECV MODEL
    # ============================================================

    sav_file = best_csv_path.replace(
        '_mean_test_scores.csv',
        '.sav'
    )

    with open(sav_file, 'rb') as f:
        rfe_model = pickle.load(f)

    return best_run_id, rfe_model


def select_rfe_features(
    X_train,
    X_test,
    rfe_model,
    max_rank
):
    """
    Select training and test features based on their RFE ranking.

    Retains features with an RFE ranking less than or equal to
    max_rank, using the rankings from the fitted RFECV model.

    Parameters:
        X_train: Training feature DataFrame.
        X_test: Test feature DataFrame.
        rfe_model: Fitted RFECV model containing feature rankings.
        max_rank: Maximum RFE ranking to retain.

    Returns:
        X_train_subset_df: Training DataFrame containing selected features.
        X_test_subset_df: Test DataFrame containing selected features.
    """

    # ============================================================
    # SELECT FEATURES BASED ON RFE RANKING
    # ============================================================

    # Identify features with an RFE ranking less than or equal
    # to the specified maximum ranking.

    include_columns = X_train.columns[
        rfe_model.ranking_ <= max_rank
    ]

    # ============================================================
    # GENERATE REDUCED TRAINING AND TEST DATASETS
    # ============================================================

    # Retain the selected features in both training and test datasets,
    # ensuring that both contain the same feature columns.

    X_train_subset_df = X_train[include_columns]

    X_test_subset_df = X_test[include_columns]

    return X_train_subset_df, X_test_subset_df


def fit_and_predict(
    tile_model,
    X_train,
    y_train,
    X_test
):
    """
    Fit a classification model on the training data and generate
    positive-class prediction probabilities for the test data.

    Parameters:
        tile_model: Classification estimator supporting predict_proba().
        X_train: Training feature matrix.
        y_train: Training target labels.
        X_test: Test feature matrix.

    Returns:
        test_pred_proba: Predicted probabilities for the positive class.
    """

    # ============================================================
    # FIT MODEL
    # ============================================================

    # Fit the supplied model using the training features and labels.

    tile_model.fit(X_train, y_train)

    # ============================================================
    # GENERATE TEST PREDICTIONS
    # ============================================================

    # Generate class probabilities for the test data.
    # Extract the probabilities corresponding to the positive class
    # (class 1).

    test_pred_proba = tile_model.predict_proba(X_test)[:, 1]

    return test_pred_proba


def calculate_and_save_shap(
    tile_model,
    X_test,
    shap_save_path
):
    """
    Calculate SHAP values for the test dataset and save the resulting
    SHAP Explanation object as a pickle file.

    Parameters:
        tile_model: Fitted tree-based model to explain.
        X_test: Test feature DataFrame used to calculate SHAP values.
        shap_save_path: Output path for the saved SHAP Explanation object.

    Returns:
        None.
    """

    # ============================================================
    # INITIALISE SHAP EXPLAINER
    # ============================================================

    # Initialise a TreeExplainer using the fitted model to calculate
    # SHAP values for the supplied test dataset.

    explainer = shap.TreeExplainer(tile_model)

    # ============================================================
    # CALCULATE SHAP VALUES
    # ============================================================

    # Calculate the contribution of each feature to the model
    # predictions for each sample in the test dataset.

    shap_values = explainer.shap_values(X_test)

    # ============================================================
    # CREATE SHAP EXPLANATION OBJECT
    # ============================================================

    # Combine the SHAP values, expected model output, original feature
    # values and feature names into a SHAP Explanation object.

    shap_explanation = shap.Explanation(
        values=shap_values,
        base_values=explainer.expected_value,
        data=X_test.values,
        feature_names=X_test.columns.tolist()
    )

    # ============================================================
    # SAVE SHAP EXPLANATION
    # ============================================================

    # Save the SHAP Explanation object as a pickle file for subsequent
    # analysis and visualisation.

    with open(shap_save_path, 'wb') as f:
        pickle.dump(shap_explanation, f)


# ================================================================
# Run-key loading and model construction
# ================================================================

# Hyperparameter columns written to the run keys by the grid-script
# generators, in the order they appear after the identifier columns.

RF_PARAM_COLUMNS = [
    'n_estimators',
    'max_depth',
    'min_samples_split',
    'min_samples_leaf',
    'max_features'
]

XGB_PARAM_COLUMNS = [
    'n_estimators',
    'max_depth',
    'learning_rate',
    'subsample',
    'colsample_bytree',
    'gamma',
    'scale_pos_weight',
    'min_child_weight'
]


def load_run_key(
    run_key_path,
    model_type,
    outer_fold,
    shuffle=None
):
    """
    Load the hyperparameters written by a grid-script generator
    for one outer fold (and, for recurrence models, one shuffle).

    The returned DataFrame is indexed by the run index parsed from
    each run's name (e.g. 'Fold_00000_Run_00012' -> 12), so it
    matches the run index in the RFECV output filenames regardless
    of the row order in the file.

    Parameters:
        run_key_path: Path to the run-key text file.
        model_type: 'rf' or 'xgboost'.
        outer_fold: Outer fold whose runs are required.
        shuffle: Shuffle index for recurrence run keys, which have
                 an extra shuffle column; None otherwise.

    Returns:
        hyperparameters_df: One row of hyperparameter values (as
            written, i.e. strings) per run, indexed by run index.
    """

    # ============================================================
    # READ RUN KEY
    # ============================================================

    param_columns = (
        RF_PARAM_COLUMNS if model_type == 'rf'
        else XGB_PARAM_COLUMNS
    )

    id_columns = (
        ['name', 'fold'] if shuffle is None
        else ['name', 'shuffle', 'fold']
    )

    # Read every value as a string so that entries such as 'None'
    # and 'sqrt' are kept exactly as written; build_model() converts
    # each one to the type the estimator expects.

    hyperparameters_df = pd.read_csv(
        run_key_path,
        sep=r'\s+',
        header=None,
        names=id_columns + param_columns,
        dtype=str,
        keep_default_na=False
    )

    # ============================================================
    # SELECT THIS FOLD (AND SHUFFLE)
    # ============================================================

    keep = hyperparameters_df['fold'].astype(int) == outer_fold

    if shuffle is not None:
        keep &= hyperparameters_df['shuffle'].astype(int) == shuffle

    hyperparameters_df = hyperparameters_df[keep]

    # ============================================================
    # INDEX BY RUN INDEX
    # ============================================================

    hyperparameters_df.index = (
        hyperparameters_df['name']
        .str.extract(r'Run_(\d+)$', expand=False)
        .astype(int)
    )

    if hyperparameters_df.index.has_duplicates:
        raise ValueError(
            f"Duplicate run indices in {run_key_path}. Re-run the "
            "generator, which rewrites the run key from scratch."
        )

    return hyperparameters_df


def _int_or_none(value):
    """Convert a run-key entry to an int, or None if written as 'None'."""

    return None if value == 'None' else int(float(value))


def _float_or_str(value):
    """Convert a run-key entry to a float, leaving e.g. 'sqrt' as a string."""

    try:
        return float(value)

    except ValueError:
        return value


def build_model(
    model_type,
    run_params,
    **extra_params
):
    """
    Build an unfitted classifier from one row of a run key, using
    the same fixed settings as the generated RFECV scripts.

    Parameters:
        model_type: 'rf' or 'xgboost'.
        run_params: One row of the DataFrame from load_run_key().
        extra_params: Additional estimator arguments, e.g.
                      class_weight='balanced'.

    Returns:
        model: Unfitted RandomForestClassifier or XGBClassifier.
    """

    if model_type == 'rf':

        return RandomForestClassifier(
            n_estimators=int(run_params['n_estimators']),
            max_depth=_int_or_none(run_params['max_depth']),
            min_samples_split=int(run_params['min_samples_split']),
            min_samples_leaf=int(run_params['min_samples_leaf']),
            max_features=_float_or_str(run_params['max_features']),
            random_state=8,
            **extra_params
        )

    return XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        use_label_encoder=False,
        n_jobs=-1,
        random_state=8,
        n_estimators=int(run_params['n_estimators']),
        max_depth=int(run_params['max_depth']),
        learning_rate=float(run_params['learning_rate']),
        subsample=float(run_params['subsample']),
        colsample_bytree=float(run_params['colsample_bytree']),
        gamma=float(run_params['gamma']),
        scale_pos_weight=float(run_params['scale_pos_weight']),
        min_child_weight=float(run_params['min_child_weight']),
        **extra_params
    )


# ================================================================
# Recurrence data, patient-level folds and selected models
# (shared with the patient-level models)
# ================================================================

# Columns that are not model predictors in the recurrence task.
# 'gleason' is deliberately kept: it is a recurrence predictor.
# Must match the list in the recurrence grid-script generators, as
# the RFECV feature rankings refer to the remaining columns in order.

RECURRENCE_EXCLUDE_COLUMNS = [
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
]


def load_recurrence_tiles(
    tissue_proportion=0.7,
    tumour_proportion=0.7
):
    """
    Load the recurrence tile data, filtered and scored exactly as in
    the recurrence grid-script generators.

    Keeps tiles meeting the tissue and tumour thresholds from the two
    Gleason 7 categories (gleason 1 or 2) and adds clinical_score:
        0: Gleason 1, recurrence     1: Gleason 2, recurrence
        2: Gleason 1, control        3: Gleason 2, control

    Returns:
        df_tiles: Tile-level DataFrame with a fresh RangeIndex.
    """

    df_tiles = pd.read_csv(
        FEATURE_DIR + 'normalised_recur_feature_df.csv',
        low_memory=False
    )

    df_tiles = df_tiles[
        (df_tiles['tissue_proportion'] >= tissue_proportion)
        & (df_tiles['tumour_proportion'] >= tumour_proportion)
        & df_tiles['gleason'].isin([1, 2])
    ].reset_index(
        drop=True
    )

    conditions = [
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 0.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 0.0)
    ]

    df_tiles['clinical_score'] = np.select(
        conditions,
        range(0, 4)
    )

    return df_tiles


def create_patient_dataframe(df_tiles):
    """
    Create one row per patient with Gleason category, case status,
    clinical score and tile count.

    Patients appear in order of first appearance in df_tiles, the
    same order as looping over df_tiles['patient_id'].unique(), so
    the fold assignments match those used by the tile-level models.
    """

    return (
        df_tiles
        .groupby('patient_id', as_index=False, sort=False)
        .agg(
            gleason=('gleason', 'first'),
            case=('case', 'first'),
            clinical_score=('clinical_score', 'first'),
            total_tiles=('case', 'size')
        )
    )


def assign_tile_folds(
    df_tiles,
    folds_csv_file
):
    """
    Assign every tile to the predefined fold of its patient.

    Patients are ordered by clinical score and then by descending
    tile count before the fold list in folds_csv_file is applied,
    as in the grid-script generators.

    Parameters:
        df_tiles: Tile-level DataFrame with a RangeIndex (e.g. after
                  reset_index(drop=True)).
        folds_csv_file: Fold-assignment CSV in FOLDS_DIR.

    Returns:
        fold_assignments: Array giving the fold of each tile.
    """

    stratification_df = (
        create_patient_dataframe(df_tiles)
        .sort_values(
            by=['clinical_score', 'total_tiles'],
            ascending=[True, False]
        )
        .copy()
        .reset_index()
    )

    _, _, fold_assignments = patient_tile_stratifier(
        stratification_df,
        df_tiles,
        folds_csv_file
    )

    return fold_assignments


def load_best_recurrence_model(
    shuffle,
    outer_fold,
    model_type
):
    """
    Select the best recurrence RFECV run for one shuffle and outer
    fold, using the mean inner-CV scores, and build its classifier.

    Parameters:
        shuffle: Shuffle index (folds_random_NNN.csv).
        outer_fold: Outer fold.
        model_type: 'rf' or 'xgboost'.

    Returns:
        run_id: Selected run index.
        rfe_model: Fitted RFECV object (use its ranking_).
        tile_model: Unfitted classifier with the run's hyperparameters.
    """

    task_name = 'recur_vs_nonrecur_' + model_type

    hyperparameters_df = load_run_key(
        os.path.join(
            CODE_PARENT_DIR + task_name + '/',
            task_name + '.txt'
        ),
        model_type,
        outer_fold,
        shuffle=shuffle
    )

    csv_pattern = os.path.join(
        FEATURE_DIR + 'tile_level/' + task_name + '/',
        f'shuffle_{shuffle:03d}',
        task_name + '_shuffle_'
        + str(shuffle)
        + '_outer_fold_test_'
        + str(outer_fold).zfill(5)
        + '_run_*_tile_mean_test_scores.csv'
    )

    run_id, rfe_model = select_best_rfecv_model(
        glob(csv_pattern),
        set(hyperparameters_df.index)
    )

    tile_model = build_model(
        model_type,
        hyperparameters_df.loc[run_id]
    )

    return run_id, rfe_model, tile_model


# ================================================================
# Normal vs tumour
# ================================================================

def generate_tumour_tile_probabilities(outer_fold, model_type):

    # ============================================================
    # PATHS AND SETTINGS
    # ============================================================

    if model_type not in ('rf', 'xgboost'):
        raise ValueError(
            "model_type must be either 'rf' or 'xgboost'"
        )

    data_path = (
        FEATURE_DIR
        + 'normalised_gleason_tumour_feature_df.csv'
    )

    tissue_proportion = 0.7
    lower_tumour_proportion = 0.1
    upper_tumour_proportion = 0.9

    task_name = 'gleason_7_10_vs_90_tumour_' + model_type

    output_dir = FEATURE_DIR + 'tile_level/' + task_name + '/'

    code_dir = CODE_PARENT_DIR + task_name + '/'


    # ============================================================
    # SELECT BEST RFECV RUN AND BUILD MODEL
    # ============================================================

    hyperparameters_df = load_run_key(
        os.path.join(code_dir, task_name + '_runkey.txt'),
        model_type,
        outer_fold
    )

    csv_pattern = os.path.join(
        output_dir,
        'normal_vs_tumour_' + model_type + '_outer_fold_test_'
        + str(outer_fold).zfill(5)
        + '_run_*_tile_mean_test_scores.csv'
    )

    run_id, rfe_model = select_best_rfecv_model(
        glob(csv_pattern),
        set(hyperparameters_df.index)
    )

    tile_model = build_model(
        model_type,
        hyperparameters_df.loc[run_id]
    )


    # ============================================================
    # OUTPUT DIRECTORY
    # ============================================================

    outer_fold_output_dir = (
        output_dir
        + 'outer_fold_output/'
    )

    os.makedirs(
        outer_fold_output_dir,
        exist_ok=True
    )


    # ============================================================
    # LOAD AND PREPARE DATA
    # ============================================================

    df_tiles = pd.read_csv(
        data_path,
        low_memory=False
    )

    df_tiles = df_tiles[
        df_tiles['tissue_proportion'] >= tissue_proportion
    ]

    df_tiles = df_tiles[
        (df_tiles['tumour_proportion'] >= upper_tumour_proportion)
        | (df_tiles['tumour_proportion'] <= lower_tumour_proportion)
    ]

    df_tiles = df_tiles[
        (df_tiles['gleason'] == 1)
        | (df_tiles['gleason'] == 2)
    ]

    df_tiles = df_tiles.reset_index(
        drop=True
    )

    print(df_tiles.head())

    patient_ids = list(
        df_tiles.patient_id.unique()
    )

    conditions = [
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 0.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 0.0)
    ]

    df_tiles['clinical_score'] = np.select(
        conditions,
        range(0, 4)
    )

    df_tiles.loc[
        df_tiles['tumour_proportion'] <= lower_tumour_proportion,
        'tumour_proportion'
    ] = 0

    df_tiles.loc[
        df_tiles['tumour_proportion'] >= upper_tumour_proportion,
        'tumour_proportion'
    ] = 1

    gleasons = []
    cases = []
    total_tiles = []
    clinical_scores = []

    for patient_id in patient_ids:

        gleasons.append(
            df_tiles[
                df_tiles.patient_id == patient_id
            ].gleason.unique()[0]
        )

        cases.append(
            df_tiles[
                df_tiles.patient_id == patient_id
            ].case.unique()[0]
        )

        clinical_scores.append(
            df_tiles[
                df_tiles.patient_id == patient_id
            ].clinical_score.unique()[0]
        )

        total_tiles.append(
            len(
                df_tiles[
                    df_tiles.patient_id == patient_id
                ].case
            )
        )

    patient_df = pd.DataFrame({
        'patient_id': patient_ids,
        'gleason': gleasons,
        'case': cases,
        'clinical_score': clinical_scores,
        'total_tiles': total_tiles
    })

    stratification_df = (
        patient_df
        .sort_values(
            by=[
                'clinical_score',
                'total_tiles'
            ],
            ascending=[
                True,
                False
            ]
        )
        .copy()
        .reset_index()
    )


    # ============================================================
    # PATIENT-LEVEL STRATIFICATION
    # ============================================================

    folds_csv_file = os.path.join(
        FOLDS_DIR,
        'outer_folds_data.csv'
    )

    _, _, fold_assignments = patient_tile_stratifier(
        stratification_df,
        df_tiles,
        folds_csv_file
    )


    # ============================================================
    # TRAIN/TEST SPLIT
    # ============================================================

    df_train_tiles = df_tiles[
        fold_assignments != outer_fold
    ].reset_index(
        drop=True
    )

    X_train = df_train_tiles.drop(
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
            'tumour_proportion'
        ],
        axis=1
    ).copy()

    y_train = df_train_tiles[
        'tumour_proportion'
    ]

    df_test_tiles = df_tiles[
        fold_assignments == outer_fold
    ].reset_index(
        drop=True
    )

    X_test = df_test_tiles.drop(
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
            'tumour_proportion'
        ],
        axis=1
    ).copy()

    y_test = df_test_tiles[
        'tumour_proportion'
    ]


    # ============================================================
    # RFE FEATURE SELECTION
    # ============================================================

    X_train_rfe, X_test_rfe = select_rfe_features(
        X_train,
        X_test,
        rfe_model,
        MAX_RANK
    )


    # ============================================================
    # FIT MODEL AND PREDICT
    # ============================================================

    test_pred_proba = fit_and_predict(
        tile_model,
        X_train_rfe,
        y_train,
        X_test_rfe
    )


    # ============================================================
    # SAVE TILE-LEVEL PREDICTIONS
    # ============================================================

    tumour_probabilities_df = df_test_tiles[
        [
            'patient_id',
            'slide_id',
            'case',
            'scene',
            'tile',
            'quadrant',
            'clinical_score',
            'gleason',
            'tissue_proportion',
            'tumour_proportion'
        ]
    ].copy()

    tumour_probabilities_df.loc[
        :,
        'tumour_probability'
    ] = test_pred_proba

    output_filename = (
        'outer_fold_'
        + str(outer_fold).zfill(5)
        + '_tile_level_tumour_probabilities.csv'
    )

    print(
        outer_fold_output_dir
        + output_filename
    )

    tumour_probabilities_df.to_csv(
        outer_fold_output_dir
        + output_filename,
        index=False
    )


    # ============================================================
    # CALCULATE ROC AUC
    # ============================================================

    test_roc_auc = roc_auc_score(
        y_test,
        test_pred_proba
    )

    print('roc_auc:')
    print(test_roc_auc)


    # ============================================================
    # CALCULATE AND SAVE SHAP VALUES
    # ============================================================

    print("Fitting SHAP values...")

    shap_save_path = os.path.join(
        outer_fold_output_dir,
        f"outer_fold_{str(outer_fold).zfill(5)}_shap_output.pkl"
    )

    calculate_and_save_shap(
        tile_model,
        X_test_rfe,
        shap_save_path
    )


# ================================================================
# Gleason 3 vs 4
# ================================================================

def generate_gleason_tile_probabilities(outer_fold, model_type):

    # ============================================================
    # PATHS AND SETTINGS
    # ============================================================

    if model_type not in ('rf', 'xgboost'):
        raise ValueError(
            "model_type must be either 'rf' or 'xgboost'"
        )

    data_path = (
        FEATURE_DIR
        + 'normalised_gleason_tumour_feature_df.csv'
    )

    gleason_annotation_parent_dir = (
        'Y:/processed_data/pre_processed_data/clinical/prostate/'
        'chiip_cohort/overlay_tissue_tumour_gleason_annotations/'
    )

    tumour_proportion = 0.7
    tissue_proportion = 0.7

    task_name = 'gleason_3_vs_4_' + model_type

    output_dir = FEATURE_DIR + 'tile_level/' + task_name + '/'

    code_dir = CODE_PARENT_DIR + task_name + '/'


    # ============================================================
    # SELECT BEST RFECV RUN AND BUILD MODEL
    # ============================================================

    hyperparameters_df = load_run_key(
        os.path.join(code_dir, task_name + '_runkey.txt'),
        model_type,
        outer_fold
    )

    csv_pattern = os.path.join(
        output_dir,
        task_name + '_outer_fold_test_'
        + str(outer_fold).zfill(5)
        + '_run_*_tile_mean_test_scores.csv'
    )

    run_id, rfe_model = select_best_rfecv_model(
        glob(csv_pattern),
        set(hyperparameters_df.index)
    )

    # The Random Forest RFECV runs used balanced class weights.
    extra_params = (
        {'class_weight': 'balanced'} if model_type == 'rf'
        else {}
    )

    tile_model = build_model(
        model_type,
        hyperparameters_df.loc[run_id],
        **extra_params
    )


    # ============================================================
    # OUTPUT DIRECTORY
    # ============================================================

    outer_fold_output_dir = output_dir + 'outer_fold_output/'
    os.makedirs(
        outer_fold_output_dir,
        exist_ok=True
    )


    # ============================================================
    # LOAD AND PREPARE DATA
    # ============================================================

    df_tiles = pd.read_csv(
        data_path,
        low_memory=False
    )

    df_tiles = df_tiles.reset_index(
        drop=True
    )

    conditions = [
        (df_tiles['gleason'] == 0) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 3) & (df_tiles['case'] == 1.0),
        (df_tiles['gleason'] == 0) & (df_tiles['case'] == 0.0),
        (df_tiles['gleason'] == 1) & (df_tiles['case'] == 0.0),
        (df_tiles['gleason'] == 2) & (df_tiles['case'] == 0.0),
        (df_tiles['gleason'] == 3) & (df_tiles['case'] == 0.0)
    ]

    df_tiles['clinical_score'] = np.select(
        conditions,
        range(0, 8)
    )

    gleason_6_8_df = df_tiles[
        (df_tiles['tissue_proportion'] > tissue_proportion)
        & (df_tiles['tumour_proportion'] > tumour_proportion)
        & (
            (df_tiles['gleason'] == 0)
            | (df_tiles['gleason'] == 3)
        )
    ].copy()

    gleason_6_8_df['gleason_4'] = (
        gleason_6_8_df['gleason'] == 3
    ).astype(int)

    gleason_6_8_df['gleason_3'] = (
        gleason_6_8_df['gleason'] == 0
    ).astype(int)

    gleason_7_df = df_tiles[
        (df_tiles['tissue_proportion'] > tissue_proportion)
        & (df_tiles['tumour_proportion'] > tumour_proportion)
        & (
            (df_tiles['gleason'] == 1)
            | (df_tiles['gleason'] == 2)
        )
    ].copy()


    # ============================================================
    # LOAD GLEASON ANNOTATION DATA
    # ============================================================

    csv_files = [
        os.path.join(
            gleason_annotation_parent_dir,
            f
        )
        for f in os.listdir(
            gleason_annotation_parent_dir
        )
        if f.endswith('_1000.csv')
    ]

    all_dfs = []

    for file_path in csv_files:

        print(f"Loading: {file_path}")

        all_dfs.append(
            pd.read_csv(file_path)
        )

    combined_df = pd.concat(
        all_dfs,
        ignore_index=True
    )

    combined_df.rename(
        columns={
            'tumour_gleason4_fraction_of_tissue_area':
                'gleason_4_proportion',
            'tumour_gleason3_fraction_of_tissue_area':
                'gleason_3_proportion'
        },
        inplace=True
    )

    gleason_scoring_df = combined_df[
        (combined_df['tissue_fraction_of_tile_area'] > tissue_proportion)
        & (
            (combined_df['gleason_4_proportion'] > tumour_proportion)
            | (combined_df['gleason_3_proportion'] > tumour_proportion)
        )
    ].copy()

    merged_7_df = gleason_7_df.merge(
        gleason_scoring_df,
        on=[
            'slide_id',
            'scene',
            'tile',
            'quadrant'
        ],
        suffixes=(
            '_df7',
            '_df_scoring'
        ),
        how='inner'
    )

    merged_7_df.drop(
        columns=[
            'tumour_total_fraction_of_tissue_area',
            'tumour_other_fraction_of_tissue_area',
            'tissue_fraction_of_tile_area',
            'row',
            'col',
            'quadrant_row',
            'quadrant_col'
        ],
        inplace=True
    )

    merged_7_df['gleason_4'] = np.round(
        merged_7_df['gleason_4_proportion']
    )

    merged_7_df['gleason_3'] = np.round(
        merged_7_df['gleason_3_proportion']
    )

    merged_7_df.drop(
        columns=[
            'gleason_4_proportion',
            'gleason_3_proportion'
        ],
        inplace=True
    )

    gleason_df = pd.concat(
        [
            merged_7_df,
            gleason_6_8_df
        ],
        ignore_index=True
    )

    gleason_df.drop(
        columns=[
            'area',
            'decision',
            'gleason_3'
        ],
        inplace=True
    )


    # ============================================================
    # PATIENT-LEVEL STRATIFICATION
    # ============================================================

    unique_patients = gleason_df['patient_id'].unique()

    patient_records = []

    for unique_patient in unique_patients:

        single_patient_df = gleason_df[
            gleason_df['patient_id'] == unique_patient
        ]

        total_tiles = len(single_patient_df)

        clinical_score = single_patient_df[
            'clinical_score'
        ].unique()[0]

        total_gleason_4 = np.sum(
            single_patient_df['gleason_4']
        )

        total_gleason_3 = total_tiles - total_gleason_4

        patient_records.append({
            "patient_id": unique_patient,
            "total_tiles": total_tiles,
            "total_gleason_4": total_gleason_4,
            "total_gleason_3": total_gleason_3,
            "proportion_3": total_gleason_3 / total_tiles,
            "clinical_score": clinical_score
        })

    patient_df = pd.DataFrame(
        patient_records
    )

    stratification_df = (
        patient_df
        .copy()
        .sort_values(
            by=[
                'clinical_score',
                'total_gleason_3',
                'total_tiles'
            ],
            ascending=[
                True,
                False,
                False
            ]
        )
        .reset_index()
    )

    folds_csv_file = os.path.join(
        FOLDS_DIR,
        'outer_folds_data.csv'
    )

    _, _, fold_assignments = patient_tile_stratifier(
        stratification_df,
        gleason_df,
        folds_csv_file
    )


    # ============================================================
    # TRAIN/TEST SPLIT
    # ============================================================

    df_train_tiles = gleason_df[
        fold_assignments != outer_fold
    ].reset_index(drop=True)

    X_train = df_train_tiles.drop(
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
            'gleason_4'
        ],
        axis=1
    ).copy()

    y_train = df_train_tiles['gleason_4']

    df_test_tiles = gleason_df[
        fold_assignments == outer_fold
    ].reset_index(drop=True)

    X_test = df_test_tiles.drop(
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
            'gleason_4'
        ],
        axis=1
    ).copy()

    y_test = df_test_tiles['gleason_4']


    # ============================================================
    # RFE FEATURE SELECTION
    # ============================================================

    X_train_rfe, X_test_rfe = select_rfe_features(
        X_train,
        X_test,
        rfe_model,
        MAX_RANK
    )

    print('number of columns: ')
    print(X_train_rfe.shape[1])


    # ============================================================
    # FIT MODEL AND PREDICT
    # ============================================================

    test_pred_proba = fit_and_predict(
        tile_model,
        X_train_rfe,
        y_train,
        X_test_rfe
    )


    # ============================================================
    # SAVE TILE-LEVEL PREDICTIONS
    # ============================================================

    gleason_probabilities_df = df_test_tiles[
        [
            'patient_id',
            'slide_id',
            'case',
            'scene',
            'tile',
            'quadrant',
            'clinical_score',
            'gleason',
            'gleason_4',
            'tissue_proportion',
            'tumour_proportion'
        ]
    ].copy()

    gleason_probabilities_df.loc[
        :,
        'gleason_4_probability'
    ] = test_pred_proba

    output_filename = (
        'outer_fold_'
        + str(outer_fold).zfill(5)
        + '_tile_level_gleason_probabilities.csv'
    )

    print(
        outer_fold_output_dir + output_filename
    )

    gleason_probabilities_df.to_csv(
        outer_fold_output_dir + output_filename,
        index=False
    )


    # ============================================================
    # CALCULATE ROC AUC
    # ============================================================

    test_roc_auc = roc_auc_score(
        y_test,
        test_pred_proba
    )

    print('roc_auc:')
    print(test_roc_auc)


    # ============================================================
    # CALCULATE AND SAVE SHAP VALUES
    # ============================================================

    print("Fitting SHAP values...")

    shap_save_path = os.path.join(
        outer_fold_output_dir,
        f"outer_fold_{str(outer_fold).zfill(5)}_shap_output.pkl"
    )

    calculate_and_save_shap(
        tile_model,
        X_test_rfe,
        shap_save_path
    )


# ================================================================
# Recurrence vs non-recurrence
# ================================================================


def generate_recurrent_tile_probabilities(shuffle, outer_fold, model_type):

    # ============================================================
    # PATHS AND SETTINGS
    # ============================================================

    if model_type not in ('rf', 'xgboost'):
        raise ValueError(
            "model_type must be either 'rf' or 'xgboost'"
        )

    task_name = 'recur_vs_nonrecur_' + model_type

    output_dir = FEATURE_DIR + 'tile_level/' + task_name + '/'


    # ============================================================
    # SELECT BEST RFECV RUN AND BUILD MODEL
    # ============================================================

    _, rfe_model, tile_model = load_best_recurrence_model(
        shuffle,
        outer_fold,
        model_type
    )


    # ============================================================
    # OUTPUT DIRECTORY
    # ============================================================

    outer_fold_output_dir = os.path.join(
        output_dir,
        'outer_fold_output',
        f'shuffle_{shuffle:03d}'
    )

    os.makedirs(
        outer_fold_output_dir,
        exist_ok=True
    )


    # ============================================================
    # LOAD AND PREPARE DATA
    # ============================================================

    df_tiles = load_recurrence_tiles()


    # ============================================================
    # CREATE FOLD ASSIGNMENTS
    # ============================================================

    fold_assignments = assign_tile_folds(
        df_tiles,
        os.path.join(
            FOLDS_DIR,
            f'folds_random_{shuffle:03d}.csv'
        )
    )


    # ============================================================
    # TRAIN/TEST SPLIT
    # ============================================================

    df_train_tiles = df_tiles[
        fold_assignments != outer_fold
    ].reset_index(
        drop=True
    )

    df_test_tiles = df_tiles[
        fold_assignments == outer_fold
    ].reset_index(
        drop=True
    )


    # ============================================================
    # PREPARE TRAINING AND TEST DATA
    # ============================================================

    X_train = df_train_tiles.drop(
        RECURRENCE_EXCLUDE_COLUMNS,
        axis=1
    ).copy()

    y_train = df_train_tiles['case']

    X_test = df_test_tiles.drop(
        RECURRENCE_EXCLUDE_COLUMNS,
        axis=1
    ).copy()

    y_test = df_test_tiles['case']

    # Ensure the prediction data have precisely the same feature
    # columns, in the same order, as the training data.
    X_test = X_test.reindex(
        columns=X_train.columns
    )


    # ============================================================
    # RFE FEATURE SELECTION
    # ============================================================

    X_train_rfe, X_test_rfe = select_rfe_features(
        X_train,
        X_test,
        rfe_model,
        MAX_RANK
    )

    print('number of columns: ')
    print(X_train_rfe.shape[1])


    # ============================================================
    # FIT MODEL AND PREDICT
    # ============================================================

    test_pred_proba = fit_and_predict(
        tile_model,
        X_train_rfe,
        y_train,
        X_test_rfe
    )


    # ============================================================
    # SAVE TILE-LEVEL RECURRENCE PROBABILITIES
    # ============================================================

    metadata_columns_output = [
        'patient_id',
        'slide_id',
        'case',
        'scene',
        'tile',
        'quadrant',
        'clinical_score',
        'gleason',
        'tissue_proportion',
        'tumour_proportion'
    ]

    recurrence_probabilities_df = df_test_tiles[
        metadata_columns_output
    ].copy()

    recurrence_probabilities_df.loc[
        :,
        'prob_recurrence'
    ] = test_pred_proba

    output_filename = (
        'shuffle_'
        + str(shuffle).zfill(3)
        + '_outer_fold_'
        + str(outer_fold).zfill(5)
        + '_tile_level_recur_probabilities_'
        + model_type
        + '.csv'
    )

    print(
        os.path.join(
            outer_fold_output_dir,
            output_filename
        )
    )

    recurrence_probabilities_df.to_csv(
        os.path.join(
            outer_fold_output_dir,
            output_filename
        ),
        index=False
    )


    # ============================================================
    # CALCULATE ROC AUC
    # ============================================================

    test_roc_auc = roc_auc_score(
        y_test,
        test_pred_proba
    )

    print('roc_auc:')
    print(test_roc_auc)


    # ============================================================
    # CALCULATE AND SAVE SHAP VALUES
    # ============================================================

    print("Fitting SHAP values...")

    shap_save_path = os.path.join(
        outer_fold_output_dir,
        (
            f'shuffle_{shuffle:03d}_'
            f'outer_fold_{str(outer_fold).zfill(5)}'
            f'_shap_output.pkl'
        )
    )

    calculate_and_save_shap(
        tile_model,
        X_test_rfe,
        shap_save_path
    )

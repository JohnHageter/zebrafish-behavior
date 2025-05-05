"""
# %% infer_dataset.py
# By Ramona Optics Inc. Copyright 2024

This script provides a method to load a pre-trained behavior classification model
and MCAM dataset and infer the classifications of interest. The model consists of
two parts, the Principle Component Analysis (PCA) transformation and the classifier
algorithm.
"""

import numpy as np
from dataset import (
    flatten_feature_vectors,
    preprocess_vectors,
    align_windowed_dataset,
    _PCA,
    compile_windowed_information,
)
from utils import load_model, sort_key
from tqdm import tqdm


def infer_dataset(
        tracking_dataset,
        window_length,
        *,
        pca_path,
        model_path,
        output_filepath=None,
        stimulus="none"
):
    well_ids = np.asarray(tracking_dataset.well_id)
    sorted_well_ids = np.array(sorted(well_ids.flatten(), key=sort_key))

    tracking_information = np.asarray(tracking_dataset.tracking_information)
    windowed_information = compile_windowed_information(tracking_information, window_length)

    model = load_model(model_path)

    all_results = []
    for well_id in tqdm(sorted_well_ids, desc="Inferring behaviors..."):
        well_index = np.where(well_ids == well_id)
        well_data = windowed_information[:, well_index[0], well_index[1], ...].squeeze()

        aligned_dataset = align_windowed_dataset(well_data)
        feature_vector = flatten_feature_vectors(aligned_dataset)
        feature_vector = preprocess_vectors(feature_vector)

        try:
            fv = feature_vector.copy()
            fv[np.isnan(fv)] = 0
            experimental_feature_vector = _PCA(fv, load_path=pca_path)
            results = model.predict(experimental_feature_vector)

            results = majority_vote(results, window_length, stimulus)
            all_results.append(results)
        except:
            print(f"Feature vector for well {well_id} contains NaNs")

    all_results = np.array(all_results)

    if output_filepath is not None:
        np.save(output_filepath, all_results)

    return all_results


def majority_vote(results, window_length, stimulus):
    num_time_points = results.shape[0] + window_length - 1
    time_point_votes = np.zeros((num_time_points,), dtype=int)
    
    vote_counts = [list() for _ in range(num_time_points)]
    
    for window_idx, prediction in enumerate(results):
        for time_point in range(window_idx, window_idx + window_length):
            vote_counts[time_point].append(prediction)
    
    for i, votes in enumerate(vote_counts):
        if votes:
            # Cbend trumps all other votes
            if votes.count(2) >= 2 and stimulus == "acoustic":
                time_point_votes[i] = 2
            else:
                time_point_votes[i] = max(set(votes), key=votes.count)
    
    return time_point_votes
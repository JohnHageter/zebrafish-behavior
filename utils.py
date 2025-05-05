"""
# %% utils.py
# By Ramona Optics Inc. Copyright 2024

Helper functions used to load and save models and datasets as well as define parameters.

"""

import pickle
import numpy as np
from datetime import datetime
from pathlib import Path
import pandas as pd
import xarray as xr


behavior_mapping_24wp = {
    'stationary': 0,
    'scoot': 1,
    'turn': 2,
    'c-bend': 3,
    'o-bend': 4,
}

behavior_mapping_96wp = {
    'stationary': 0,
    'movement': 1,
    'c-bend': 2,
    'o-bend': 3,
}


behavior_mapping_24wp_colors = {
    'stationary': '#4C1D4BFF',
    'scoot': '#811E5AFF',
    'turn': '#B61657FF',
    'c-bend': '#E23442FF',
    'o-bend': '#F2704DFF',
}

behavior_mapping_96wp_colors = {
    'stationary': '#4C1D4BFF',
    'movement': '#811E5AFF',
    'c-bend': '#E23442FF',
    'o-bend': '#F2704DFF',
}


window_length = 40


def save_model(model, save_path):
    with open(save_path, 'wb') as f:
        pickle.dump(model, f)


def load_model(model_path):
    return pickle.load(open(model_path, 'rb'))


def make_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def get_software_frame_rate(dataset):
    if 'software_timestamp' not in dataset:
        raise ValueError("dataset does not contain the software_timestamp key")

    software_timestamp = dataset.software_timestamp
    frame_number_axis = software_timestamp.get_axis_num('frame_number')

    n_frames = software_timestamp.shape[frame_number_axis]
    if n_frames <= 1:
        raise ValueError("Frame rate computation requires more than 1 frame to have been acquired.")

    start_times = np.take(software_timestamp.data, 0, axis=frame_number_axis)
    end_times = np.take(software_timestamp.data, -1, axis=frame_number_axis)

    frame_time_delta = (end_times - start_times) / (n_frames - 1)
    # convert to seconds
    frame_time_delta = frame_time_delta / np.timedelta64(1, 's')
    frame_time_delta = frame_time_delta.mean()

    frame_rate = 1 / frame_time_delta
    return frame_rate


def get_bin_mode(dataset):
    y = dataset.y.data
    y_diff = y[1] - y[0]
    return int(abs(y_diff))


def compile_array(array, array_subset, stack=False):
    if stack:
        array_subset = array_subset.reshape((1,) + array_subset.shape)
    if array is None:
        array = array_subset
    else:
        array = np.concatenate([array, array_subset], axis=0)

    return array


def sort_key(item):
    letter = item[0]
    number = int(item[1:])
    return letter, number


def get_array_shape(dataset):
    try:
        image_y = dataset.sizes['image_y']
    except KeyError:
        image_y = 1

    try:
        image_x = dataset.sizes['image_x']
    except KeyError:
        image_x = 1

    return image_y, image_x


def find_clusters_indices(array, value=1):
    clusters = []
    start_idx = None

    for i in range(len(array)):
        if array[i] == value:
            if start_idx is None:
                start_idx = i
        else:
            if start_idx is not None:
                clusters.append((start_idx, i - 1))
                start_idx = None

    # Handle case where the last region ends at the last element of the array
    if start_idx is not None:
        clusters.append((start_idx, len(array) - 1))

    return np.array(clusters)


def load_tracking_dataset(dataset_path):
    dataset_path = Path(dataset_path) / 'metadata.nc'
    tracking_metadata = dataset_path.parent / 'tracking_metadata.nc'
    if not tracking_metadata.is_file():
        raise RuntimeError('Tracking metadata not found.')

    dataset = xr.open_dataset(dataset_path)
    tracking_metadata = xr.open_dataset(tracking_metadata)
    dataset['tracking_information'] = tracking_metadata['tracking_information']

    if 'skeleton_information' in tracking_metadata:
        dataset['skeleton_information'] = tracking_metadata['skeleton_information']
    if 'fish_length_information' in tracking_metadata:
        dataset['fish_length_information'] = tracking_metadata['fish_length_information']
    if 'tail_information' in tracking_metadata:
        dataset['tail_information'] = tracking_metadata['tail_information']
    if 'eye_information' in tracking_metadata:
        dataset['eye_information'] = tracking_metadata['eye_information']

    return dataset


def get_wellplate_config(dataset):
    well_plate = dataset.wellplate_config_rows * dataset.wellplate_config_columns
    if well_plate == 96:
        well_radius = 0.004  # boundary threshold in m
        behavior_mapping = behavior_mapping_96wp
    elif well_plate == 24:
        well_radius = 0.0085  # boundary threshold in m
        behavior_mapping = behavior_mapping_24wp
    else:
        raise RuntimeError("Only 24 and 96 well plates are currently supported.")

    return well_plate, well_radius, behavior_mapping


def get_results_dataframe(tracking_metadata, results):
    # transpose results so that frame number is row and columns are well index
    results = results.T.astype(np.uint8)

    well_ids = np.asarray(tracking_metadata.well_id)
    sorted_well_ids = np.array(sorted(well_ids.flatten(), key=sort_key))

    df = pd.DataFrame(data=results, columns=sorted_well_ids)

    df.index.name = 'Frame Number'

    return df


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

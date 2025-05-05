"""
# %% dataset.py
# By Ramona Optics Inc. Copyright 2024

Functions used for organizing ML datasets of vectorized windowed behavior tracking
data and processing these vectors in training and inference pipelines.

"""

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.decomposition import PCA
from utils import save_model, load_model


def _get_window_heading(windowed_well_data, *, reference_indices=[3, 0]):
    vector = windowed_well_data[0, [reference_indices[0], reference_indices[1]]]
    vector = np.diff(vector, axis=0)
    padded_vector = np.pad(vector, ((0, 0), (0, 1)), mode='constant')
    return padded_vector


def _compute_rotation(heading):
    v1 = np.array([[-1, 0, 0]], dtype=np.float32)
    rotation, rssd = Rotation.align_vectors(v1, heading)
    rotation = rotation.as_matrix()
    return rotation


def align_window(
        windowed_well_data,
        *,
        reference_indices=[3, 0],
        N_keypoints=8,
        aligned_window=None,
):
    window_size = windowed_well_data.shape[0]
    windowed_well_data = windowed_well_data.copy()
    heading = _get_window_heading(windowed_well_data, reference_indices=reference_indices)
    try:
        rotation = _compute_rotation(heading)
    except:
        return windowed_well_data
    rotations = np.stack([rotation] * window_size, axis=0)
    keypoint_indices = np.arange(0, N_keypoints)
    # rotate then translate
    for i in keypoint_indices:
        # add a zero at [:, 2] because rotations are shape [:, 3, 3]
        padded_data = np.pad(
            windowed_well_data[:, i, :],
            ((0, 0), (0, 1)),
            mode='constant'
        )
        rotated = np.einsum('ijk,ik->ij', rotations, padded_data)
        aligned_window[:, i, :] = rotated[..., :2]

    # take the egocentric reference frame and translate all points
    # so that all keypoints start from (0, 0) in the first frame of
    # each window
    normalized_aligned_window = aligned_window - aligned_window[0, :, :2]
    aligned_window[...] = normalized_aligned_window

    return normalized_aligned_window


def compile_windowed_information(tracking_information, window_length):
    N_windows = tracking_information.shape[0] - window_length
    array_shape = (tracking_information.shape[1], tracking_information.shape[2])
    N_keypoints = tracking_information.shape[3]

    windowed_info = np.full(
        (N_windows, window_length, array_shape[0], array_shape[1], N_keypoints, 2),
        fill_value=np.nan,
        dtype=np.float32,
    )
    for i in range(N_windows):
        windowed_info[i] = tracking_information[i:i + window_length, ..., :2]

    windowed_info = np.transpose(windowed_info, (0, 2, 3, 1, 4, 5))

    return windowed_info


def align_windowed_dataset(windowed_dataset):
    N_windows = windowed_dataset.shape[0]
    window_length = windowed_dataset.shape[1]
    N_keypoints = windowed_dataset.shape[2]
    aligned_dataset = np.full(
        (N_windows, window_length, N_keypoints, 2),
        fill_value=np.nan,
        dtype=np.float32,
    )
    for i in range(N_windows):
        aligned_dataset[i] = align_window(
            windowed_dataset[i],
            aligned_window=aligned_dataset[i],
        )
    return aligned_dataset


def flatten_feature_vectors(aligned_dataset):
    N_windows = aligned_dataset.shape[0]
    window_size = aligned_dataset.shape[1]
    N_keypoints = aligned_dataset.shape[2]
    feature_vector = np.full(
        (N_windows, window_size * N_keypoints * 2),
        fill_value=np.nan,
        dtype=np.float32,
    )
    for w in range(N_windows):
        feature_vector[w] = aligned_dataset[w].flatten()

    return feature_vector


def _PCA(
        feature_vector,
        *,
        N_components=0.95,
        input_model=None,
        save_path=None,
        load_path=None
):
    if load_path is None and input_model is None:
        pca_model = PCA(
            n_components=N_components,
            whiten=False,
            random_state=2023,
        )
        pca_model.fit(feature_vector)
        if save_path == 'return':
            return pca_model.transform(feature_vector), pca_model
        if save_path:
            save_model(pca_model, save_path)
    else:
        if input_model is not None:
            pca_model = input_model
        else:
            pca_model = load_model(load_path)

    return pca_model.transform(feature_vector)


def preprocess_vectors(X, well_plate):
    # 20240722 - max and min are computed for
    # the training dataset N = 5,377,320
    if well_plate == 24:
        X_max = 1636
        X_min = -1636
    elif well_plate == 96:
        X_max = 738
        X_min = -698
    else:
        raise RuntimeError("Only 24 and 96 well plates are currently supported.")

    scaled_X = -1.0 + 2.0 * (X - X_min) / (X_max - X_min)
    return scaled_X

"""
# %% tracking_data_analysis.py
# By Ramona Optics Inc. Copyright 2024

Analysis functions for integration with MCAM datasets and computations
regarding zebrafish motion tracking including data filtering and denoising.

"""

from utils import get_bin_mode
import numpy as np
from skimage.restoration import denoise_wavelet, estimate_sigma
from utils import get_software_frame_rate
import xarray as xr


system_variables_to_keep = (
    'image_name',
    'notes',
    '__falcon.dna__',
    '__owl_sys_info__',
    '__owl_version__',
    '__sys_version__',
)

tracked_keypoints = (
    'snout',
    'L_eye',
    'R_eye',
    'center',
    'caudal_fin',
    'mid_tail',
    'between_center_and_mid',
    'between_mid_and_caudal',
)


def _tqdm(*_, **__):
    return _[0]


def interpolate_nan_points(points_vector):
    # https://stackoverflow.com/questions/6518811/interpolate-nan-values-in-a-numpy-array
    nans = np.isnan(points_vector)

    def f():
        return lambda z: z.nonzero()[0]

    points_vector[nans] = np.interp(f()(nans), f()(~nans), points_vector[~nans])
    return points_vector


def _convert_tracking_dataset_units(tracking_dataset, *,
                                    invert_y_axis=True,
                                    units='m'):
    """Convert tracking dataset units.

    Convert tracking data units to meters (or other SI unit) from
    pixel coordinates and move the coordinate system origin from the
    top left of each frame to the center.

    Parameters
    ----------
    dataset : mcam_dataset

    Returns
    -------
    dataset: mcam_dataset
        Tracking dataset with units converted to SI units measured from
        the center of each frame.

    Notes
    -----
    """
    # make a copy of input dataset so that we do not mutate user data
    tracking_dataset = tracking_dataset.copy(deep=True)

    bin_mode = get_bin_mode(tracking_dataset)
    # subtract half of each image dimension from coordinates to move
    # coordinate system origin to the center of each image
    # We add the bin_mode to ensure that the numbers are consistently centered
    # even after the user bin's the data.
    #     x: between 0 and 255 (inclusively)
    # would have an offset of 128 making the new range
    #        -128 to 127
    #     x between 0 and 252, (inclusively) every 4 (0, 4, 8, ... 248, 252)
    # Would be recentered
    #        -128 to 124
    y_offset = (tracking_dataset.y.data.max() -
                tracking_dataset.y.data.min() +
                bin_mode) / 2
    x_offset = (tracking_dataset.x.data.max() -
                tracking_dataset.x.data.min() +
                bin_mode) / 2
    tracking_dataset.tracking_information.data[..., 0] -= y_offset
    tracking_dataset.tracking_information.data[..., 1] -= x_offset

    if invert_y_axis:
        # The raw tracking output held in the tracking dataset yields a (x,y)
        # coordinate system with signs of each quadrant in the form:
        # -x/-y | +x/-y
        # -------------
        # -x/+y | +x/+y

        # Inverting the 'y' coordinate by multiplying by -1 results in a standard
        # coordinate system of the form:
        # -x/+y | +x/+y
        # -------------
        # -x/-y | +x/-y

        # 'y' is represented by index '0' in the last dimension of tracking data
        tracking_dataset.tracking_information.data[..., 0] *= -1

    # convert from pixel coordinates to meters
    pixel_width = float(tracking_dataset['pixel_width'])
    if units == 'm':
        # Nothing to do, the units of the pixel width are already in meters
        pass
    elif units == 'cm':
        pixel_width = pixel_width * 1E2
    elif units == 'mm':
        pixel_width = pixel_width * 1E3
    elif units == 'um':
        pixel_width = pixel_width * 1E6
    elif units == 'nm':
        pixel_width = pixel_width * 1E9
    else:
        raise ValueError(f'Selected unit {units} is not supported.')

    tracking_dataset.tracking_information.data[..., :2] *= pixel_width

    return tracking_dataset


def add_timeseries_variable_to_dataset(dataset):
    if 'software_timestamp' not in dataset:
        raise ValueError("Software_timestamp not found in dataset."
                         "We require the software_timestamp to create the time variable.")
    # make sure to divide by 1 s to convert the dtype to float
    time = (
        dataset.software_timestamp -
        dataset.software_timestamp[0]
    ) / np.timedelta64(1, 's')
    return dataset.merge({'time': time})


def generate_tracking_dataset(dataset, *, units='m'):
    """Generate tracking dataset.

    Generate tracking dataset by dropping irrelevant information from full
    dataset and renaming internal Ramona variable names to user-friendly names.

    Parameters
    ----------
    dataset : mcam_dataset

        The MCAM dataset that includes the tracking_information to be analyzed.


    units: "m", "cm", "mm", "um", or "nm"

        Length units to be used during the analysis.

    Returns
    -------
    tracking_dataset: mcam_dataset
        Dataset containing ``tracking_information`` where all
        unneeded variables have been removed.

    Notes
    -----

    """
    variables_to_keep = (
        'frame_number',
        'image_y',
        'image_x',
        'well_id',
        'well_row_letter',
        'well_column_number',

        # Needed for unit conversion
        # we would like to save 'pixel_width' further so that we
        # can define the pixel_width in our final output
        'pixel_width',
        'y', 'x',

        # Needed for frame rate and time computation
        'software_timestamp',

        'tracking_model',
        'tracking_keypoint',
        'tracking_location',
        'tracking_information',
        'skeleton_segments',
        'skeleton_parameters',
        'skeleton_information',
        'tail_keypoints',
        'tail_parameters',
        'tail_information',
        'fish_length_information',
        'fish_lengths',
        'eye_parameters',
        'eye_information',

    ) + system_variables_to_keep

    variables_to_drop = tuple(
        v
        for v in dataset.variables
        if v not in variables_to_keep
    )
    tracking_dataset = dataset.drop_vars(variables_to_drop)
    if 'tracking_information' in tracking_dataset:
        tracking_dataset = _convert_tracking_dataset_units(
            tracking_dataset, units=units)

    # save just the first software_timestamp as the
    # 'acquisition_timestamp' to display in the final output
    acquisition_time = str(tracking_dataset.software_timestamp[0].data)
    tracking_dataset['acquisition_timestamp'] = acquisition_time

    # ensure that time is recorded in the dataset for exporting
    if 'time' not in tracking_dataset.variables:
        tracking_dataset = add_timeseries_variable_to_dataset(tracking_dataset)

    # these variables are used to convert between units.
    # We drop them here since the important aspects have been
    # integrated into the data variables themselves at this point
    tracking_dataset = tracking_dataset.drop_vars(
        ['y', 'x', 'software_timestamp']
    )

    return tracking_dataset


def compute_heading(tracking_dataset):
    tracking_information = np.asarray(tracking_dataset.tracking_information)
    snout_yx = tracking_information[..., 0, :2]  # snout is 0 index
    center_yx = tracking_information[..., 3, :2]  # center is 3 index
    y_diff = snout_yx[..., 0] - center_yx[..., 0]
    x_diff = snout_yx[..., 1] - center_yx[..., 1]
    heading_angles = np.arctan2(y_diff, x_diff)
    heading_angles = np.degrees(heading_angles)
    heading_angles[heading_angles < 0] += 360

    return heading_angles


def compute_heading_difference(tracking_dataset):
    heading_angles = compute_heading(tracking_dataset)
    heading_diff = np.diff(heading_angles, axis=0)
    heading_change = (heading_diff + 180) % 360 - 180

    return heading_change


def _create_movement_metric_dataarrays(tracking_dataset):
    # Ideally we could use get_stack_dimension, but
    # that doesn't work so well for pure metadata without
    # an 'images' variable
    # stack_dimension = mcam_data.get_stack_dimension(dataset)
    # N_frames = dataset.dims[stack_dimension]
    # Just assume it is called `frame_number`.
    N_frames = tracking_dataset.sizes['frame_number']
    N_images = (len(tracking_dataset.image_y), len(tracking_dataset.image_x))

    movement_metrics = xr.DataArray(
        np.full(
            (N_frames, N_images[0], N_images[1], 2),
            fill_value=np.nan,  # we use nan to indicate no data.
            dtype=float),
        dims=(
            tracking_dataset.frame_number.name,
            'image_y', 'image_x',
            'tracking_metrics'
        ),
        coords={
            'tracking_metrics': ['distance_traveled', 'speed'],
        },
        name='movement_metrics',
    )

    # this second xarray drops frame number from the dimensions and only stores
    # scalar values for each well
    key_movement_metrics = xr.DataArray(
        np.full(
            (N_images[0], N_images[1], 3),
            fill_value=np.nan,  # we use nan to indicate no data.
            dtype=float),
        dims=(
            'image_y', 'image_x',
            'key_tracking_metrics'
        ),
        coords={
            'key_tracking_metrics': ['total_distance_traveled',
                                     'percent_missed',
                                     'peak_speed'],
        },
        name='key_movement_metrics',
    )

    return movement_metrics, key_movement_metrics


def compute_distance_traveled(
    well_data, *, confidence_threshold=0.1,
):
    well_data = np.asarray(well_data)
    # fraction of missed points
    # the three columns of well_data are 'y', 'x', 'likelihood' in that order
    non_confident_points = well_data[:, 2] < confidence_threshold

    # Copy the data so we can change it
    yx_data = well_data[:, :2].copy()

    # interpolate between points missing data by making non-confident values
    # None and then interpolate these values
    yx_data[non_confident_points] = np.nan

    # Vertices may be nan if they were never tracked, or if the tracking
    # code is not confident.
    nan_count = np.isnan(yx_data[:, 0]).sum()

    fraction_missed = nan_count / yx_data.shape[0]
    percent_missed = fraction_missed * 100

    if nan_count == yx_data.shape[0]:
        yx_data[:, :2] = 0.
    else:
        yx_data[:, 0] = interpolate_nan_points(yx_data[:, 0])
        try:
            yx_data[:, 1] = interpolate_nan_points(yx_data[:, 1])
        except:
            a = 0

    difference = np.diff(yx_data, axis=0)
    distance_traveled = np.sqrt(difference[:, 0] ** 2 + difference[:, 1] ** 2)
    # concatenate '0' with distance traveled so that the first data point which was
    # removed by the difference function is always zero because nothing has moved
    # during the first frame
    distance_traveled = np.concatenate([
        np.zeros((1,), dtype=distance_traveled.dtype),
        distance_traveled,
    ])
    total_distance_traveled = np.sum(distance_traveled)

    return distance_traveled, total_distance_traveled, percent_missed


def compute_speed(distance_traveled, *, frame_rate):
    sample_period = 1 / frame_rate
    speed = distance_traveled / sample_period
    peak_speed = speed.max()

    return speed, peak_speed


def compile_derived_metrics(
        tracking_dataset,
        *,
        tracked_keypoint='center',
        denoise=False,
        confidence_threshold=0.1,
):
    """Add derived tracking data to a new xarray dataset.

    Once a video dataset has been acquired and analyzed (inferred),
    this function will compute distance traveled and speed and
    compile these metrics into the originating dataset
    (potentially just the metadata).

    Parameters
    ----------
    tracking_dataset : tracking_dataset
        MCAM xarray dataset with tracking information

    tracked_keypoint : str
        Keypoint to track. Generally 'center' is used. Check specific model used for options.

    denoise : bool
        If True, tracking data will be smoothed using wavelet denoising prior to
        distance traveled and speed computations.

    confidence_threshold: float
        Confidence threshold used to exclude data points below. Data points below this value
        will automatically be interpolated between linearly.

    Returns
    -------
    tracking_dataset: tracking_dataset
        Dataset augmented with new data variables called 'tracked_keypoint',
        'movement_metrics' and 'key_movement_metrics'.
    """
    frame_interval = (
        tracking_dataset['time'].data[-1] - tracking_dataset['time'].data[0]
    ) / len(tracking_dataset['time'] - 1)
    frame_rate = 1 / frame_interval

    denoising_information = None
    if denoise:
        original_data = np.asarray(tracking_dataset.tracking_information).copy()
        tracking_dataset.tracking_information[...], denoising_information = denoise_tracking_data(
            tracking_dataset,
            wavelet='sym4',
        )

    N_images = (len(tracking_dataset.image_y), len(tracking_dataset.image_x))
    # Create an empty derived metric information data array
    # The likelihood of nan means "untracked" data.
    movement_metrics, key_movement_metrics = _create_movement_metric_dataarrays(tracking_dataset)
    # select just the data corresponding to the 'tracked_keypoint'
    keypoint_index = tracked_keypoints.index(tracked_keypoint)
    for index in np.ndindex(N_images):
        vertices = tracking_dataset.tracking_information.isel({
            'image_y': index[0],
            'image_x': index[1],
            'tracking_keypoint': keypoint_index,
        })

        distance_traveled, total_distance_traveled, percent_missed = compute_distance_traveled(
            vertices,
            confidence_threshold=confidence_threshold
        )
        speed, peak_speed = compute_speed(
            distance_traveled,
            frame_rate=frame_rate
        )

        movement_metrics[
            :,
            index[0],
            index[1],
            0,  # 0 is distance traveled
        ] = distance_traveled

        movement_metrics[
            :,
            index[0],
            index[1],
            1,  # 1 is speed
        ] = speed

        key_movement_metrics[
            index[0],
            index[1],
            0,  # 0 is total_distance_traveled
        ] = total_distance_traveled

        key_movement_metrics[
            index[0],
            index[1],
            1,  # 1 is percent_missed
        ] = percent_missed

        key_movement_metrics[
            index[0],
            index[1],
            2,  # 2 is peak_speed
        ] = peak_speed

    # Copy the information in at the end
    # all at once, so that we don't slowly modify the user's dataset
    tracking_dataset['movement_metrics'] = movement_metrics
    tracking_dataset['key_movement_metrics'] = key_movement_metrics
    tracking_dataset['tracked_keypoint'] = tracked_keypoint

    if denoise:
        tracking_dataset.tracking_information[...] = original_data

    return tracking_dataset, denoising_information


def interpolate_tracking_well(well_data, *, confidence_threshold=0.1, n_keypoints=8):
    """Interpolates missing data in a single well

    Fills in `np.nan` and low-confidence values in a tracked well with linearly interpolated data.
    If any keypoint contains only nan or low-confidence data, it will be returned with only nans.

    Parameters
    ----------
    well_data : one well's tracking.information

    confidence_threshold : float
        minimum confidence for a point to remain in the dataset

    n_keypoints : int
        number of keypoints

    Returns
    -------

    """
    # interpolate all missing data
    for keypoint_index in range(n_keypoints):
        keypoint_tracking_data = well_data[..., keypoint_index, :]
        keypoint_non_confident_points = (
            keypoint_tracking_data[..., 2] < confidence_threshold
        )
        keypoint_tracking_data[keypoint_non_confident_points] = np.nan
        if np.all(np.isnan(keypoint_tracking_data)):
            continue
        keypoint_tracking_data[..., 0] = interpolate_nan_points(
            keypoint_tracking_data[..., 0]
        )
        keypoint_tracking_data[..., 1] = interpolate_nan_points(
            keypoint_tracking_data[..., 1]
        )
    return well_data


def _create_outlier_information_dataarray(dataset, name, *, tracked_keypoints):
    # Creates empty DataArray mask for filtering

    n_frames = dataset.sizes["frame_number"]
    n_images = (len(dataset.image_y), len(dataset.image_x))
    n_keypoints = len(tracked_keypoints)

    outlier_information = xr.DataArray(
        np.full(
            (n_frames, n_images[0], n_images[1], n_keypoints),
            fill_value=True,
            dtype=bool,
        ),
        dims=(dataset.frame_number.name, "image_y", "image_x", "tracking_keypoint"),
        name=name,
    )
    return outlier_information


def _outlier_mask_filter(
    tracking_dataset,
    mask,
    filter_all=True,
    min_region_length=4,
    interpolate=False
):
    """Filters out all outliers given a mask

    Parameters
    ----------
    tracking_dataset : mcam_dataset

    mask :
        mask output from outlier function, or product of several

    filter_all : bool
        whether to filter all points in a frame if one point is filtered

    min_region_length : int
        minimum allowable region length of unfiltered frames

    interpolate : bool
        whether to interpolate

    Returns
    -------
    tracking_dataset :
        modified `tracking_information` DataArray with values filtered
    """

    info = np.asarray(tracking_dataset.tracking_information.copy())
    window_size = (min_region_length,) + tuple(info.shape[1:-1])

    # modifies mask with filter_all parameter
    if filter_all:
        mask = np.all(mask, axis=-1)
        output = np.full((8, 3), np.nan)
        window_size = window_size[:-1]
    else:
        output = np.full(3, np.nan)

    # window filtering
    if min_region_length > 1:
        for i, view in enumerate(
            np.lib.stride_tricks.sliding_window_view(mask, window_size).squeeze()
        ):
            mask[i] = np.all(view, axis=0)

    # applies the mask, where the mask is False
    info[mask == 0] = output

    # linear interpolation
    if interpolate:
        for i in range(info.shape[1]):
            for j in range(info.shape[2]):
                interpolated = interpolate_tracking_well(info[:, i, j])
                info[:, i, j] = interpolated

    return info


def _wellplate_boundary_outliers(tracking_dataset, well_radius=None):
    """Detects data anomalies outside a well

    Parameters
    ----------
    tracking_dataset : mcam_dataset

    well_radius : well radius in meters
        None will only filter anomalies outside the image (good for square wellplates)
        0.0085 is reasonable for round 24WP, 0.0058 for round 48WP, 0.004 for round 96WP
        Those have a small buffer and can potentially be tightened for well-centered images

    Returns
    -------
    mask :
        boolean mask with same shape as tracking_information where False notes outlier data
    """

    tracking_data = np.asarray(tracking_dataset.tracking_information[..., :2]).copy()
    centroid = float(tracking_dataset.well_keypoints[-1, -1, -1]) / 2

    # creates mask
    mask = _create_outlier_information_dataarray(
        tracking_dataset,
        "wellplate_boundary_outliers",
        tracked_keypoints=tracked_keypoints,
    )

    if well_radius is None:
        mask = np.logical_and(mask, np.all(tracking_data >= 0, axis=-1))
        mask = np.logical_and(mask, np.all(tracking_data <= centroid * 2, axis=-1))

    else:
        # calculates center distances
        tracking_data -= centroid
        dists = np.sqrt(np.sum(tracking_data**2, axis=-1))

        # computes mask
        well_radius /= float(tracking_dataset.pixel_width)
        mask = np.logical_xor(mask, dists > well_radius)

    return mask


def _speed_outliers(tracking_dataset, top_speed=0.120):
    """Detects data anomalies by speed

    Parameters
    ----------
    tracking_dataset : mcam_dataset

    top_speed :
        maximum allowable speed in meters per second

    Returns
    -------
    mask :
        boolean mask with same shape as tracking_information where False notes outlier data
    """

    # pixel threshold calculation
    pixel_threshold = float(
        top_speed
        / (
            tracking_dataset.pixel_width
            * get_software_frame_rate(tracking_dataset)
        )
    )
    tracking_data = np.asarray(tracking_dataset.tracking_information[..., :2]).copy()

    # calculates frame-by-frame speeds
    displacements = np.diff(tracking_data, n=1, axis=0)
    speeds = np.sqrt(np.sum(displacements**2, axis=-1))
    speeds = np.pad(speeds, ((1, 0), (0, 0), (0, 0), (0, 0)))

    # creates and computes mask
    mask = _create_outlier_information_dataarray(
        tracking_dataset, "speed_outliers", tracked_keypoints=tracked_keypoints
    )
    mask = np.logical_xor(mask, speeds > pixel_threshold)
    return mask


def _center_of_mass_outliers(
    tracking_dataset,
    com_radius=0.7,
    com_keypoints=(0, 3, 4, 5, 6, 7),
):
    """Detects data anomalies by distance from center of mass

    Parameters
    ----------
    tracking_dataset : mcam_dataset

    com_radius : float
        maximum allowable distance from center of mass (in fish-lengths)

    com_keypoints : tuple or None
        either input a tuple of keypoint indices to include when computing
        CoM, or None to include all keypoints. This can be important for
        example with zebrafish keypoints because including the eye keypoints
        will bias the CoM towards the front of the animal.

    Returns
    -------
    mask : boolean mask with same shape as tracking_information where False notes outlier data
    """

    # calculates distances
    tracking_data = np.asarray(tracking_dataset.tracking_information[..., :2]).copy()
    if com_keypoints:
        mass_points = tracking_data[..., com_keypoints, :]
    else:
        mass_points = tracking_data
    centers = np.mean(mass_points, axis=-2, keepdims=True)
    tracking_data -= centers
    distances_from_center = np.sqrt(np.sum(tracking_data**2, axis=-1))

    # turns distances into threshold and filters
    lengths = np.expand_dims(tracking_dataset.fish_length_information[..., 0], (0, -1))
    radii_away = distances_from_center / lengths
    mask = _create_outlier_information_dataarray(
        tracking_dataset, "center_outliers", tracked_keypoints=tracked_keypoints
    )
    mask = np.logical_xor(mask, radii_away > com_radius)

    return mask


def _create_data_modifier_information_dataarray(parameters, info='filtering'):
    infos = ['filtering', 'denoising']
    if info not in infos:
        raise ValueError(f'Data modifier dataarray information must be one of {infos}.')

    # There is a requirement that this array has a consistent dtype to be
    # put back into the xarray. Make everything a string because this is the
    # only dtype satisfying filtering and denoising parameters.
    data_modifier_information = xr.DataArray(
        data=np.array(list(parameters.values()), dtype='<U'),
        dims=(f'{info}_parameters'),
        coords={
            f'{info}_parameters': list(parameters.keys()),
        },
        name=f'{info}_information',
    )
    return data_modifier_information


def filter_anomalies(
    tracking_dataset,
    *,
    well_radius: float = None,
    com_radius: float = 0.7,
    top_speed: float = 0.120,
    filter_all: bool = False,
    min_region_length: int = 4,
    interpolate: bool = True,
):
    """Runs all anomaly detection filtering in one function including
    center of mass filtering, wellplate boundary filtering, and speed
    filtering.

    Parameters
    ----------
    tracking_dataset : mcam dataset

    well_radius : float
        radius of well in meters, for wellplate_boundary_outliers

    com_radius : float
        allowable radius, in animal-lengths, for center_of_mass_outliers

    top_speed : float
        top allowable speed in meters/s, for speed_outliers

    filter_all : bool
        whether to filter all points in a bad frame, for outlier_mask_filter

    min_region_length : int
        minimum unfiltered region size, for outlier_mask_filter

    interpolate : bool
        whether to interpolate, for outlier_mask_filter

    Returns
    -------
    data : np.array representing tracking_information with anomalies removed
    """

    # if there are less frames in the dataset than the 'min_region_length', dont filter
    N_frames = tracking_dataset.sizes['frame_number']
    if N_frames < min_region_length:
        filtering_information = None
        return tracking_dataset.tracking_information, filtering_information

    filtering_parameters = {
        "well_radius": well_radius,
        "com_radius": com_radius,
        "top_speed": top_speed,
        "filter_all": filter_all,
        "min_region_length": min_region_length,
        "interpolate": interpolate,
    }
    filtering_information = _create_data_modifier_information_dataarray(
        filtering_parameters,
        info='filtering',
    )

    # filtering
    mask = _center_of_mass_outliers(tracking_dataset, com_radius=com_radius)
    mask *= _wellplate_boundary_outliers(tracking_dataset, well_radius=well_radius)
    mask *= _speed_outliers(tracking_dataset, top_speed=top_speed)

    new_tracking = _outlier_mask_filter(
        tracking_dataset,
        mask,
        filter_all=filter_all,
        min_region_length=min_region_length,
        interpolate=interpolate,
    )

    return new_tracking, filtering_information


def denoise_tracking_data(
        tracking_dataset,
        *,
        wavelet="sym4",
):
    """Removes noise from tracking data and smooths it

    Parameters
    ----------
    tracking_dataset : mcam dataset

    wavelet :
        which wavelet to use for the wavelet transform.
        any of the pywt.wavelist outputs can be input here
        defaults to the sym4 wavelet

    Returns
    -------
    data : np.array
        denoised tracking_information

    denoising_information : xarray
        denoising parameters used for smoothing

    """

    # reshaping for skimage
    tracking_info = tracking_dataset.tracking_information
    data = np.asarray(tracking_info).copy()
    noisy = data[..., :-1].reshape(data.shape[0], -1)
    og_shape = data[..., :-1].shape

    # wavelet denoising
    sigmas = np.array(estimate_sigma(noisy, channel_axis=-1))
    smoothed = denoise_wavelet(
        noisy,
        channel_axis=-1,
        method="VisuShrink",
        wavelet=wavelet,
        sigma=sigmas,
        mode="soft",
    )

    smoothed = smoothed.reshape(og_shape)
    data[..., :-1] = smoothed

    denoising_parameters = {
        "wavelet": wavelet,
    }
    denoising_information = _create_data_modifier_information_dataarray(
        denoising_parameters,
        info='denoising',
    )

    return data, denoising_information

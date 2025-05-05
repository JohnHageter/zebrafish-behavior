"""
# %% visualize.py
# By Ramona Optics Inc. Copyright 2024

Functions used to visualize results of the analysis, model training,
and inference pipelines.

"""

from tracking_data_analysis import (
    compute_heading_difference,
    denoise_tracking_data,
    filter_anomalies,
    generate_tracking_dataset,
    compile_derived_metrics,
)
from tqdm import tqdm
import numpy as np
from utils import (
    sort_key,
    get_software_frame_rate,
    get_bin_mode, window_length,
)
import matplotlib.pyplot as plt
from skimage.draw import disk
from matplotlib import cm
from math import isnan
from imageio import get_writer
import cv2
from sklearn.metrics import confusion_matrix
import itertools
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path


def _label_keypoints(frame, tracking_information, keypoints_indices,
                     colormap, dotsize, frame_shape, likelihood_cutoff=0.1):
    for i_keypoint in keypoints_indices:
        keypoint_yxl = tracking_information[i_keypoint]
        color = colormap[i_keypoint]
        # index "2" is the likelihood value for each bodypart
        # ensure all keypoints are above confidence threshold
        # and keypoint values are not NaN
        likelihood = keypoint_yxl[2]
        if (
                likelihood < likelihood_cutoff or
                isnan(likelihood)
        ):
            continue

        rr, cc = disk(
            (int(keypoint_yxl[0]), int(keypoint_yxl[1])),
            dotsize,
            shape=frame_shape[:2],
        )
        frame[rr, cc] = color
    return frame


def _get_colormap(*, N_keypoints, cmap='plasma', invert=True):
    colormap = cm.ScalarMappable(cmap=cmap)
    C = colormap.to_rgba(np.linspace(0, 1, N_keypoints))
    colors = C[:, :3] * 255
    if invert:
        # invert colors from rgb to bgr
        colors = colors[:, [2, 1, 0]]
    return colors.astype(np.uint8)


def generate_subset_video(
        dataset,
        output_path,
        well_id,
        frame_start,
        frame_stop,
        rotate=True,
        N_keypoints=8,
        frame_rate=None,
):
    colormap = _get_colormap(N_keypoints=N_keypoints, cmap='plasma', invert=False)
    tracking_keypoints = list(np.asarray(dataset.tracking_keypoint))
    keypoint_indices = tuple(
        tracking_keypoints.index(i)
        for i in tracking_keypoints
    )

    well = dataset.sel({
        'image_y': int(well_id[1:]),
        'image_x': well_id[0],
        'frame_number': slice(frame_start, frame_stop)
    })

    bin_mode = get_bin_mode(dataset)
    well_data = np.asarray(well.tracking_information) / bin_mode
    well_images = np.asarray(well.images)

    if frame_rate is None:
        frame_rate = get_software_frame_rate(dataset)

    writer = get_writer(
        output_path,
        fps=frame_rate,
    )

    N_frames = well_images.shape[0]

    for fn in range(N_frames):
        frame = well_images[fn]
        tracking_frame_info = well_data[fn]

        if rotate:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        frame = _label_keypoints(
            frame,
            tracking_information=tracking_frame_info,
            keypoints_indices=keypoint_indices,
            colormap=colormap,
            dotsize=2,
            frame_shape=(256, 256, 3),
            likelihood_cutoff=0.1,
        )

        cv2.putText(
            frame,
            f'Frame: {fn + frame_start}',
            (25, 25),
            fontScale=1.,
            fontFace=2,
            color=(0, 0, 255),
            thickness=2,
        )

        writer.append_data(frame)

    writer.close()


def _setup_plot(size=(12, 6), configurations=[111], polar=False):
    fig = Figure(figsize=size)
    axs = []
    for c in configurations:
        axs.append(fig.add_subplot(c, polar=polar))
    if len(axs) == 1:
        axs = axs[0]
    return fig, axs


def _generate_plot(fig):
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    canvas.print_to_buffer()
    width, height = canvas.get_width_height()
    figure_array = np.frombuffer(
        canvas.tostring_rgb(),
        dtype=np.uint8
    ).reshape(height, width, 3)
    return figure_array


def plot_tracking_metrics(
        distance_traveled=None,
        tail_angle=None,
        heading_difference=None,
        frame_rate=120.,
):
    N_plots = 0
    for metric in [distance_traveled, tail_angle, heading_difference]:
        if metric is not None:
            N_plots += 1
    figure, axs = plt.subplots(
        nrows=N_plots, ncols=1,
        # figsize=(30.72, 10.24),
        figsize=(4, 2),
        height_ratios=[1 / 5, 3 / 5, 1 / 5]  # height_ratios=[1 / 3, 1 / 3, 1 / 3]
    )
    major_text_size = 6  # 28
    minor_text_size = 6  # 16
    x_axis_text_size = 7  # 24

    plot_index = 0
    if distance_traveled is not None:
        axs[plot_index].plot(
            distance_traveled,
            label='Displacement',
            color='k',
            linewidth=1,  # 3
        )
        axs[plot_index].set_ylabel(
            'Displacement\n(mm)', fontdict={'fontsize': major_text_size}
        )
        axs[plot_index].yaxis.set_label_coords(-0.01, 0.55)
        yticks = []  # yticks = [0.0, 0.35, 0.7]
        ytick_labels = []  # ytick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=ytick_labels, fontdict={'fontsize': minor_text_size}
        )
        ylim = [0, 0.7]
        axs[plot_index].set_ylim(ylim)
        plot_index += 1

    if tail_angle is not None:
        if len(tail_angle.shape) == 1:
            axs[plot_index].plot(
                tail_angle,
                label='Tail Angle',
                color='k',
                linewidth=1,
            )
        else:
            colors = [
                '#811E5AFF',
                '#B61657FF',
                '#E23442FF',
                '#F2704DFF',
            ]
            padding = 8
            for a in range(tail_angle.shape[1]):
                axs[plot_index].plot(
                    tail_angle[:, a] + a * padding,
                    label='Tail Angle',
                    color=colors[a],
                    linewidth=1
                )

        axs[plot_index].set_ylabel(
            'Tail\nAngles\n(degrees)', fontdict={'fontsize': major_text_size}
        )
        axs[plot_index].yaxis.set_label_coords(-0.01, 0.55)
        yticks = []  # yticks = [-150, 0, 150]
        ytick_labels = []  # ytick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=ytick_labels, fontdict={'fontsize': minor_text_size}
        )
        ylim = [-90, 90]
        axs[plot_index].set_ylim(ylim)

        plot_index += 1

    if heading_difference is not None:
        axs[plot_index].plot(heading_difference, color='k', linewidth=1)
        axs[plot_index].set_ylabel(
            'Heading\nAngle\nChange\n(degrees)', fontdict={'fontsize': major_text_size}
        )
        axs[plot_index].yaxis.set_label_coords(-0.01, 0.55)
        yticks = []  # yticks = [-150, 0, 150]
        ytick_labels = []  # ytick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=ytick_labels, fontdict={'fontsize': minor_text_size}
        )
        ylim = [-45, 45]
        axs[plot_index].set_ylim(ylim)
        # plot_index += 1

    max_timepoints = distance_traveled.shape[0]
    for ax in axs:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_xlim(0, max_timepoints)
    for ax in axs[:-1]:
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
    for plot_index in range(len(axs)):
        # if plot_index == 2:
        #     continue
        if plot_index == 3:
            axs[plot_index].yaxis.labelpad = 15
        else:
            axs[plot_index].yaxis.labelpad = 30

    xticks = [
        0,
        0.5 * max_timepoints,
        max_timepoints
    ]
    axs[plot_index].set_xticks(xticks)
    time_max = round(max_timepoints / frame_rate)
    half_time = time_max // 2
    xtick_labels = [0, half_time, time_max]
    axs[plot_index].set_xticklabels(xtick_labels, fontdict={'fontsize': x_axis_text_size})
    axs[plot_index].set_xlabel('Time (seconds)', fontdict={'fontsize': x_axis_text_size})

    # plt.tight_layout()

    return figure


def visualize_tracking_metrics(tracking_metadata, output_path):
    frame_rate = get_software_frame_rate(tracking_metadata)
    well_plate = tracking_metadata.wellplate_config_rows * tracking_metadata.wellplate_config_columns

    if well_plate == 96:
        well_radius = 0.004  # boundary threshold in mm
    elif well_plate == 24:
        well_radius = 0.0085  # boundary threshold in mm
    else:
        raise RuntimeError("Only 24 and 96 well plates are currently supported.")

    tracking_metadata.tracking_information[...], _ = filter_anomalies(
        tracking_metadata,
        well_radius=well_radius,
    )

    # tail angles has already been computed, so it is safe to smooth all tracking data
    tracking_metadata.tracking_information[...], _ = denoise_tracking_data(tracking_metadata)

    tracking_dataset = generate_tracking_dataset(tracking_metadata)
    tracking_dataset, _ = compile_derived_metrics(tracking_dataset)
    heading_differences = compute_heading_difference(tracking_metadata)

    well_ids = np.asarray(tracking_dataset.well_id)
    sorted_well_ids = np.array(sorted(well_ids.flatten(), key=sort_key))
    for i, well_id in tqdm(enumerate(sorted_well_ids)):
        well_data = tracking_dataset.sel({
            'image_y': int(well_id[1:]),
            'image_x': well_id[0],
        })
        well_index = np.where(well_ids == well_id)
        distance_traveled = np.asarray(well_data.movement_metrics)[:, 0] * 1E3  # mm
        tail_angle = np.asarray(well_data.tail_information)[:, 0, 0]
        tail_angles = np.asarray(well_data.tail_information)[:, :, 0]
        heading_difference = heading_differences[:, well_index[0], well_index[1]]

        metrics_plot = plot_tracking_metrics(
            distance_traveled=distance_traveled,
            tail_angle=tail_angles,
            heading_difference=heading_difference,
            frame_rate=frame_rate,
        )
        filepath = output_path / f'well_{well_id}_metrics.png'
        metrics_plot.savefig(filepath, dpi=300)
        filepath = output_path / f'well_{well_id}_metrics.svg'
        metrics_plot.savefig(filepath, dpi=300)
        plt.close(metrics_plot)


index_array_96 = np.array((
    ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10', 'A11', 'A12'],
    ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12'],
    ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11', 'C12'],
    ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'D11', 'D12'],
    ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12'],
    ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'F12'],
    ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'G10', 'G11', 'G12'],
    ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8', 'H9', 'H10', 'H11', 'H12']
))


index_array_24 = np.array((
    ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'],
    ['B1', 'B2', 'B3', 'B4', 'B5', 'B6'],
    ['C1', 'C2', 'C3', 'C4', 'C5', 'C6'],
    ['D1', 'D2', 'D3', 'D4', 'D5', 'D6'],
))


def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


def plot_metrics_ethogram(
        behavior,
        *,
        classes=None,
        plot_ethogram=True,
        distance_traveled=None,
        tail_angle=None,
        heading_difference=None,
        eye_distance=None,
        figure_size=None,
):
    N_labels = behavior.shape[0]
    N_columns = behavior.shape[1]
    N_plots = 1
    for metric in [distance_traveled, tail_angle, heading_difference, eye_distance]:
        if metric is not None:
            N_plots += 1

    if N_plots == 4:
        height_ratios = [1 / 6, 1 / 6, 2 / 6, 1 / 6]
    elif N_plots == 2:
        height_ratios = [1 / 2, 1 / 2]
    elif N_plots == 1:
        height_ratios = [1]
    else:
        raise RuntimeError("Invalid number of plots.")

    if figure_size is None:
        figure_size = (40.96, 15.36)

    figure, axs = plt.subplots(
        nrows=N_plots, ncols=1,
        figsize=figure_size,
        height_ratios=height_ratios,
    )
    major_text_size = 30
    minor_text_size = 16

    if N_plots == 1:
        axs = [axs]

    plot_index = 0
    if distance_traveled is not None:
        axs[plot_index].plot(
            distance_traveled,
            label='Displacement',
            color='k',
        )
        axs[plot_index].set_ylabel(
            'Displacement\n(mm)', fontdict={'fontsize': major_text_size,}
        )
        yticks = [0.0, 0.35, 0.7]
        y_tick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=y_tick_labels, fontdict={'fontsize': minor_text_size}
        )
        plot_index += 1

    if tail_angle is not None:
        axs[plot_index].plot(
            tail_angle,
            label='Tail Angle',
            color='k',
        )
        axs[plot_index].set_ylabel(
            'Tail\nAngle\n(degrees)', fontdict={'fontsize': major_text_size,}
        )
        yticks = [-150, 0, 150]
        y_tick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=y_tick_labels, fontdict={'fontsize': minor_text_size}
        )
        plot_index += 1

    if plot_ethogram:
        # ethogram
        height = 100
        ethogram = np.ones((N_labels * height, N_columns, 3), dtype=int) * 255
        for i in range(N_labels):
            color = list(ethogram_colors.values())[i]
            color = hex_to_rgb(color)
            colored = np.stack([behavior[i]] * 3, axis=-1) * color
            colored[np.all(colored == 0, axis=-1)] = 255
            ethogram[i * height:(i + 1) * height] = colored

        # offset the frames by half the hard coded window length
        offset = (window_length // 2)
        offset_ethogram = np.ones((N_labels * height, N_columns + offset, 3), dtype=int) * 255
        offset_ethogram[:, offset:] = ethogram

        axs[plot_index].imshow(offset_ethogram, aspect='auto')
        y_ticks = np.linspace(height // 2, ethogram.shape[0] - height // 2, N_labels)
        axs[plot_index].set_yticks(y_ticks)

        if classes is not None:
            axs[plot_index].set_yticklabels(classes, fontdict={'fontsize': major_text_size})
            plot_index += 1

    if heading_difference is not None:
        axs[plot_index].plot(heading_difference, color='k')
        axs[plot_index].set_ylabel(
            'Heading\nAngle\nChange\n(degrees)', fontdict={'fontsize': major_text_size,}
        )
        yticks = [-150, 0, 150]
        y_tick_labels = ['', '', '']
        axs[plot_index].set_yticks(
            ticks=yticks, labels=y_tick_labels, fontdict={'fontsize': minor_text_size}
        )
        plot_index += 1

    for ax in axs:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_xlim(0, N_columns + 60)
    for ax in axs[:-1]:
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
    for plot_index in range(len(axs)):
        if plot_index == 2:
            continue
        if plot_index == 3:
            axs[plot_index].yaxis.labelpad = 15
        else:
            axs[plot_index].yaxis.labelpad = 30

    N_frames = 1600
    xticks = [
        0,
        0.5 * N_frames,
        N_frames
    ]
    axs[plot_index].set_xticks(xticks)
    xtick_labels = [0, 5, 10]
    axs[plot_index].set_xticklabels(xtick_labels, fontdict={'fontsize': major_text_size})
    axs[plot_index].set_xlabel('Time (seconds)', fontdict={'fontsize': major_text_size})

    plt.tight_layout()

    return figure


index_array_96 = np.array((
    ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10', 'A11', 'A12'],
    ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12'],
    ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'C11', 'C12'],
    ['D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8', 'D9', 'D10', 'D11', 'D12'],
    ['E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8', 'E9', 'E10', 'E11', 'E12'],
    ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'F12'],
    ['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9', 'G10', 'G11', 'G12'],
    ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8', 'H9', 'H10', 'H11', 'H12']
))

index_array_24 = np.array((
    ['A1', 'A2', 'A3', 'A4', 'A5', 'A6'],
    ['B1', 'B2', 'B3', 'B4', 'B5', 'B6'],
    ['C1', 'C2', 'C3', 'C4', 'C5', 'C6'],
    ['D1', 'D2', 'D3', 'D4', 'D5', 'D6'],
))


ethogram_colors = {
    'stationary': '#4C1D4BFF',
    'scoot': '#811E5AFF',
    'turn': '#B61657FF',
    'c-bend': '#E23442FF',
    'o-bend': '#F2704DFF',
}


def plot_wellplate_behavior_summary(behavior_results, *, classes):
    N_wells = behavior_results.shape[0]
    N_labels = len(classes)
    if N_wells == 96:
        columns = 12
        major_text_size = 20
        minor_text_size = 18
        index_array = index_array_96
    else:
        columns = 6
        major_text_size = 14
        minor_text_size = 12
        index_array = index_array_24
    rows = N_wells // columns

    counts = np.zeros((N_wells, N_labels), dtype=int)
    for i in range(N_wells):
        counts[i, :] = np.bincount(behavior_results[i, :].astype(int), minlength=N_labels)
    counts = counts.reshape((rows, columns, N_labels))
    # invert class labels, counts, and colors to display
    # pie charts with clockwise rotation
    classes = [c.lower() for c in classes][::-1]
    counts = np.flip(counts, axis=-1)

    colors = list(ethogram_colors.values())
    colors = [hex_to_rgb(c) for c in colors]
    colors = np.asarray(colors)[::-1] / 255

    height = 20.48 * (N_wells / 96)
    width = 30.72 * (N_wells / 96)
    figure, axs = plt.subplots(
        nrows=rows, ncols=columns,
        figsize=(width, height),
    )

    for r in range(rows):
        for c in range(columns):
            wedges, texts = axs[r, c].pie(counts[r, c], colors=colors, startangle=0)
            for w in wedges:
                w.set_edgecolor('black')
            if len(index_array[r, c]) == 2:
                x_loc = -1.
            else:
                x_loc = -1.1
            axs[r, c].text(
                x_loc, 1,
                f'{index_array[r, c]}',
                fontsize=minor_text_size,
                ha='left', va='top'
            )
            axs[r, c].axis('equal')

    plt.subplots_adjust(top=1, bottom=0, left=0, right=1, hspace=0.05, wspace=0.05)
    plt.figlegend(classes, loc='lower center', ncol=N_labels, fontsize=major_text_size)

    return figure


def visualize_inference_results(tracking_metadata, behavior_data, behavior_mapping, output_path):
    results_path = Path(output_path / 'ethogram_results')
    results_path.mkdir(exist_ok=True)

    classes = list(behavior_mapping.keys())
    classes = [c.title() for c in classes]

    # tail angles has already been computed, so it is safe to smooth all tracking data
    tracking_metadata.tracking_information[...], _ = denoise_tracking_data(tracking_metadata)
    tracking_dataset = generate_tracking_dataset(tracking_metadata)
    tracking_dataset, _ = compile_derived_metrics(tracking_dataset)

    heading_differences = compute_heading_difference(tracking_metadata)

    well_ids = np.asarray(tracking_dataset.well_id)
    sorted_well_ids = np.array(sorted(well_ids.flatten(), key=sort_key))
    for i, well_id in tqdm(enumerate(sorted_well_ids), desc="Visualizing results..."):
        behavior_results = behavior_data[i]
        well_data = tracking_dataset.sel({
            'image_y': int(well_id[1:]),
            'image_x': well_id[0],
        })
        well_index = np.where(well_ids == well_id)
        # we've removed 40 datapoints from the end of each series
        # because the last 40 frames do not make a full window and
        # thus cannot be inferred by the ML model
        N_datapoints = behavior_results.shape[0]
        distance_traveled = np.asarray(well_data.movement_metrics)[:N_datapoints, 0] * 1E3  # mm
        tail_angle = np.asarray(well_data.tail_information)[:N_datapoints, 0, 0]
        heading_difference = heading_differences[:N_datapoints, well_index[0], well_index[1]]

        N_labels = len(classes)
        behavior = np.zeros((N_labels, behavior_results.shape[0]), dtype=bool)
        for label in range(N_labels):
            behavior[label][behavior_results == label] = 1

        ethogram = plot_metrics_ethogram(
            behavior,
            classes=classes,
            distance_traveled=distance_traveled,
            tail_angle=tail_angle,
            heading_difference=heading_difference,
        )
        for suffix in ['png', 'svg']:
            filepath = results_path / f'well_{well_id}_metrics_ethogram.{suffix}'
            ethogram.savefig(filepath, dpi=300)
        plt.close(ethogram)

    behavior_summary = plot_wellplate_behavior_summary(
        behavior_data,
        classes=classes,
    )
    for suffix in ['png', 'svg']:
        filepath = output_path / f'wellplate_behavior_summary.{suffix}'
        behavior_summary.savefig(filepath, dpi=300)
    plt.close(behavior_summary)

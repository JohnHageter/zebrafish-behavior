from pathlib import Path
import xarray as xr
from visualize import visualize_tracking_metrics


dataset_paths = [
    '/path/to/mcam_dataset/acquisition_0',
    # '/path/to/dataset_2',
    # '/path/to/dataset_3',
]

for dataset_path in dataset_paths:
    dataset_path = Path(dataset_path)
    dataset_output_path = dataset_path / 'results' / 'tracking_metrics'
    dataset_output_path.mkdir(exist_ok=True, parents=True)

    tracking_metadata = xr.open_dataset(dataset_path / 'tracking_metadata.nc', engine='netcdf4')

    visualize_tracking_metrics(
        tracking_metadata,
        output_path=dataset_output_path,
    )

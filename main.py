"""
# %% main.py
# By Ramona Optics Inc. Copyright 2024

This script provides a method to load a previously tracked MCAM dataset and
infer behaviors using a principle component analysis (PCA) transformation
and Random Forest Classifier (RFC) algorithm. Analysis results are plotted
as ethograms aligned with pose estimation kinematic metrics as well as
exported in tabular CSV form.
"""

from infer_dataset import infer_dataset
from pathlib import Path
from tracking_data_analysis import filter_anomalies
from utils import behavior_mapping_24wp, behavior_mapping_96wp, get_results_dataframe
from visualize import visualize_inference_results
import xarray as xr


dataset_path = '/path/to/tracked_dataset_folder'

window_length = 40

dataset_path = Path(dataset_path)

tracking_metadata = xr.open_dataset(dataset_path / 'tracking_metadata.nc')

stimulus = 'none' # 'none' or 'acoustic'

output_path = dataset_path / 'inferred_behavior_results'
output_path.mkdir(exist_ok=True)

models_directory = Path(__file__).parent / 'models'

well_plate = tracking_metadata.wellplate_config_rows * tracking_metadata.wellplate_config_columns
if well_plate == 96:
    well_radius = 0.004  # boundary threshold in m
    behavior_mapping = behavior_mapping_96wp
    pca_path = models_directory / '96wp/20240911_pca_model_RFC.pkl'
    model_path = models_directory / '96wp/20240911_model_RFC.pkl'
elif well_plate == 24:
    well_radius = 0.0085  # boundary threshold in m
    behavior_mapping = behavior_mapping_24wp
    pca_path = models_directory / '24wp/20240814_pca_model_RFC.pkl'
    model_path = models_directory / '24wp/20240814_model_RFC.pkl'

tracking_metadata.tracking_information[...], _ = filter_anomalies(
    tracking_metadata,
    well_radius=well_radius,
)

results = infer_dataset(
    tracking_metadata,
    window_length=window_length,
    pca_path=pca_path,
    model_path=model_path,
    stimulus=stimulus
)

visualize_inference_results(
    tracking_metadata,
    behavior_data=results,
    behavior_mapping=behavior_mapping,
    output_path=output_path,
)

df = get_results_dataframe(tracking_metadata, results)
output_csv_path = output_path / f'behavior_results.csv'
df.to_csv(output_csv_path)

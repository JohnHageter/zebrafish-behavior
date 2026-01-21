# Zebrafish Behavior

## Description
The goal of this project is to develop automated software to detect and quantify motor 
behaviors in zebrafish using the Kestrel Multi-Camera Array Microscope (MCAM) by Ramona Optics Inc. 

![Summary Figure](assets/summary_figure.png)


## Behaviors of Interest

| **Scoot** | **Turn** | **Acoustic Startle Like Behavior (AsLB)** | **Visual Startle Like Behavior (VsLB)** |
|----------|----------|-------------------------------------------|-----------------------------------------|
| <img src="assets/scoot.gif" width="280"/> | <img src="assets/turn.gif" width="290"/> | <img src="assets/aslb.gif" width="250"/> | <img src="assets/vslb.gif" width="260"/> |


## Installation
Mambaforge can be installed with the following commands on Linux:
```
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash "Miniforge3-$(uname)-$(uname -m).sh" -p "${HOME}/miniforge3"
rm -f "Miniforge3-$(uname)-$(uname -m).sh"
```

This Python runtime environment assumes you have Mambaforge installed.
```
mamba env create --file environment.yml -n zebrafish_behavior
mamba activate zebrafish_behavior
```


## Usage
1) In the `main.py` script, modify the `dataset_path` to the filepath to the 
MCAM dataset for analysis.

2) Run the `main.py` script. Results are saved in a subdirectory `inferred_behavior_results` within 
the dataset folder.

<br>

![Well B5 Metrics Ethogram](assets/well_B5_metrics_ethogram.png)

![Well Plate Behavior Summary](assets/wellplate_behavior_summary.png)

<br>

For more information, please see our publication in PLoS One: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0335029

Note: MCAM software versions evolve over time. This repository was last tested against MCAM python-owl
version 0.19.102, and compatibility with newer releases is not guaranteed. Minor code modifications may 
be required to run with more recent versions.

## Authors and acknowledgment
We would like to acknowledge the assistance from Dr. John Hageter and Dr. Eric Horstick of 
West Virginia University in helping us develop and validate the functionality of the 
protocol outlined here.
 

## License
[BSD 3-Clause](LICENSE)

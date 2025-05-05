# Zebrafish Behavior

## Description
The goal of this project is to develop automated software to detect and quantify motor 
behaviors in zebrafish using the Multi-Camera Array Microscope (MCAM) by Ramona Optics Inc. 

***Insert figure image***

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
1) A

2) B

3) C



For more information, please read our preprint:

## Authors and acknowledgment
We would like to acknowledge the assistance from John Hageter and Dr. Eric Horstick of 
West Virginia University in helping us develop and validate the functionality of the 
protocol outlined here.

## License
[BSD 3-Clause](LICENSE)

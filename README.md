# Gel-PISA: Gel trap Particle Image Size Analyser

This repository contains the source codes for Gel-PISA, an end-to-end Python pipeline for the systematic analysis of marine particle images from gel trap samples.


### Background and Data Acquisition

This pipeline processes image sets captured by a motorized XYZ imaging system fitted with a 12-megapixel camera and a telecentric lens  (view the instrument on the [Helmholtz Imaging platform](https://connect.helmholtz-imaging.de/instrument/229)).  The system performs an automated raster scan across the entire gel trap cup. At each position (or "section"), it captures a Z-stack—multiple images at different focal depths. A slight overlap between adjacent sections is maintained to ensure the complete and seamless reconstruction of the entire sample cup. A detailed overview of the imaging procedure is provided in the [Gel-PISA User Guide](./docs/Gel-PISA-User-Guide.pdf).

### The Gel-PISA Pipeline

Gel-PISA is a comprehensive Python pipeline designed to provide a complete workflow for processing gel trap images. It specifically addresses complex imaging challenges, including focus stacking, uneven illumination correction, high-precision stitching, and particle detection.

The key processing stages are:

*   **Focus Stacking:** Combines each Z-stack into a single, all-in-focus image for each section.
*   **Background Generation:**  Reconstructs a synthetic, particle-free background that preserves the inherent illumination gradient of the images, enabling particle isolation via background subtraction.
*   **High-Precision Stitching:** Accurately mosaics all processed sections to reconstruct the complete gel cup.
*   **Cup Area Isolation:**  Validates the geometric boundary by fitting a circle to the cup rim and crops the stitched image to this area.
*   **Particle Detection & Extraction:** Converts the cup-area isolated image into a binary (black-and-white) format to detect and extract individual particles, sorting them by size for subsequent analysis (e.g., particle size distribution and particle classification).


<p align="center"> 
  <img src="./docs/demo.png" alt="Stitched result with background" width="800">
</p>

<em>Key outputs illustrating the Gel-PISA processing sequence: (a) The original stacked and stitched color mosaic. (b) The grayscale version of the mosaic following background subtraction. (c) The cup boundary identified on the cleaned grayscale image via circle-fitting. (d) The final binary mask generated from the isolated cup area. (e) A selection of individual particles extracted from the original color mosaic using the binary mask. Note: To facilitate visualization, the images shown here are low-resolution previews of the original high-resolution outputs.</em> 

## Getting Started: Demonstration with Sample Data

This project separates code and data to ensure the repository remains lightweight while providing full reproducibility.

### Clone the Repository
Start by cloning the source code to your local machine and navigating into the repository  directory:

```bash
git clone https://github.com/namoradi/Gel-PISA.git
cd Gel-PISA
```
### Download the Dataset

The dataset required to reproduce the demonstrated results consists of 264 pre-downsampled images (~278 MB). It is archived on Zenodo (https://doi.org/10.5281/zenodo.18219395). Download the data and extract the compressed folder into the repository directory (Gel-PISA).

### Environment Setup
To ensure all scripts run correctly, create a clean Conda environment and install the dependencies using the provided `requirements.txt`.

```bash
# Create a new environment (Python 3.10 recommended)
conda create --name gel_pisa_env python=3.10

# Activate the environment
conda activate gel_pisa_env

# Install the specific libraries
pip install -r requirements.txt
```
### Execution
Once the environment is set up, execute the scripts following the sequence detailed in the [Gel-PISA User Guide](./docs/Gel-PISA-User-Guide.pdf). This document provides the complete step-by-step processing workflow and technical explanations.





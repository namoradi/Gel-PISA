# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 4 OF 9
#
# Script: make_clean.py
# Description:
# Converts the stacked image of each section to grayscale, subtracts the corresponding 
# generated background (from the previous step), and denoises the resulting image.
# For the meaning of adjustable parameters (background_factors and alpha), refer 
# to the User Guide in the "docs" directory.
# --------------------------------------------------------------------------- #

import os
import cv2
import glob 
import numpy as np
import json
import pprint 
import sys
import shutil

# Read the relevant parameters from the configuration.txt file.
with open('../configuration.txt') as f:
    variables = json.load(f) 
background_factors=variables["background_factors"]
alpha=variables["alpha"]
nr_focal_depths=variables["nr_focal_depths"]
nr_sections_along_x= variables["nr_sections_along_x"]
nr_sections_along_y=variables["nr_sections_along_y"]

print(f"Setting the minimum required variation from the background to {alpha}%.")

fileList = list()

# Path of input (stacked) images
filePath ="../outputs/imgs-stacked/" 

# Create the "imgs-clean" directory to store generated cleaned images  
dirPath = '../outputs/imgs-clean/'
try:
    if os.path.exists(dirPath):
       shutil.rmtree(dirPath, ignore_errors=True)
       print(f"Clearing existing directory: {dirPath}")
    os.mkdir(dirPath)
    print(f"Creating new directory: {dirPath}")
except OSError:
    print(f"[ERROR] Failed to create directory {dirPath}")          
    # Create the "imgs-stacked" directory     
    dirPath = '../outputs/imgs-stacked/'
   
filePathFull = filePath + 'img*.tiff'
for file in glob.glob(filePathFull):
    fileList.append(file)
fileList.sort() 
noOfFiles = len(fileList)
print("Number of stacked images found: ", noOfFiles)
enumerate(fileList)

if noOfFiles != nr_sections_along_x * nr_sections_along_y: 
    
    print("ERROR: Incorrect number of stacked images found.")
    print(f"Expected {nr_sections_along_x * nr_sections_along_y} images, but found {noOfFiles}.")
    sys.exit(1)

# Function to map image indices (IDs) to the gel cup section layout.
def get_image_id_number(num_cols, num_rows, num_depths):

    all_columns = []    
    images_per_column = num_rows * num_depths
    for col_index in range(num_cols):
        
        current_column_list = []
        start_number = 1 + col_index * images_per_column
        # Loop for each row within the current column
        for row_index in range(num_rows):
         
            current_number = start_number + row_index * num_depths
            # Format the number as a zero-padded, three-digit string (e.g., 1 -> "001")
            formatted_number = f"{current_number:03d}"
            current_column_list.append(formatted_number)
        
        all_columns.append(current_column_list)
        
    return all_columns

# Get image indices
image_id_number = get_image_id_number(nr_sections_along_x, nr_sections_along_y, nr_focal_depths)
print("Generated image label (index) according to the imaging section layout of the gel-cup area")
pprint.pprint(image_id_number)
    
# Paths of all background images
bg_paths = sorted(glob.glob("../outputs/imgs-bg/bg_c*.tiff"))
if len (bg_paths) != nr_sections_along_x: 
    
    print("ERROR: Incorrect number of background images found.")
    print(f"Expected {nr_sections_along_x} images, but found {len(bg_paths)}.")
    sys.exit(1)

background_list = []
for path in bg_paths:
    
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  
    if img is None:
        print(f"Warning: could not load {path}")
    else:
        background_list.append(img)

# Scale background (for the edge sections).
for i in range (len(background_list)):
    background_list[i]=background_list[i]*background_factors[i] 
  
# Clean and denoise the grayscale stacked images.
for c in range (nr_sections_along_x) :
    
    enumerate(image_id_number[c])
    for i in range(nr_sections_along_y):
        
      fileName= filePath +'img_stacked_'+ image_id_number[c][i] +'.tiff'    
      print ('Cleaning ', fileName)
      img_gray = cv2.imread(fileName, cv2.IMREAD_GRAYSCALE)
      clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(5,5))
      img_gray_equlaized = clahe.apply(img_gray)
      diff = abs(background_list[c]-img_gray)/(img_gray+0.001) # "+0.001" -->  insure not divided by zero
      diff_bool = diff > alpha #  alpha:relative variation with respect to the image background 
      img_clean = diff_bool*img_gray
      img_clean[np.where(img_clean== [0])] = [255]
      img_denoised= cv2.fastNlMeansDenoising(src=img_clean, h=31, templateWindowSize=7, searchWindowSize=21)
      filename = dirPath +'/img_clean_denoised_'+image_id_number[c][i]+'.tiff'
      cv2.imwrite(filename, img_denoised)
 
   


 


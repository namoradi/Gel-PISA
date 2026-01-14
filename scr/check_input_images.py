# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 1 OF 9
#
# Script: check_input_images.py
# Description:
# Serves as a preliminary validation step for the Gel-PISA by verifying that 
# the input image data is correctly structured according to user-defined parameters. 
# For the details, refer to the User Guide in the "docs" directory.
# --------------------------------------------------------------------------- #

import os
import glob 
import json
import sys
import re 

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
nr_focal_depths=variables["nr_focal_depths"]
nr_sections_along_x= variables["nr_sections_along_x"]
nr_sections_along_y=variables["nr_sections_along_y"]

nr_of_expected_images  = nr_focal_depths * nr_sections_along_y* nr_sections_along_x

print ("=========================") 
print(
    f"The gel-area imaging layout:\n"
    f"{nr_sections_along_x} sections along x, "
    f"{nr_sections_along_y} sections along y, and "
    f"{nr_focal_depths} focal depths per section."
)

filePath ="../images"
if not os.path.exists(filePath):
    print(f'ERROR: The folder "{filePath}" is missing!')
    sys.exit(1)  
         
# Get a list of all files in the filePath directory.    
all_files = glob.glob(filePath +'/*.tiff')    
nr_of_found_images=len(all_files) 

if (nr_of_found_images == nr_of_expected_images):
    
    print(f"OK: Found {nr_of_found_images} out of {nr_of_expected_images} expected images. Image count is correct.")

elif (nr_of_found_images != nr_of_expected_images):
    
  print ('ERROR: Number of images in the "images" folder is  incorrect')
  print('Expected ', nr_of_expected_images, ' images (nr_sections_along_x * nr_frames_sections_y * nr_focal_depths), but found ', nr_of_found_images, '.')
  print('Hint: If an image is missing for a specific depth within a specific section, you can use a copy of an adjacent depth and rename it accordingly.')
  sys.exit(1)

# Extract the numerical part from each filename.
found_numbers = []
for file_path in all_files:
    
    filename = os.path.basename(file_path)  
    match = re.search(r'(\d+)', filename)
    if match:
        number = int(match.group(1))
        found_numbers.append(number)
    else: 
        print(f"ERROR: Could not extract a number from the filename: '{filename}'")
        print("Please ensure all image files have a numerical index in their name.")
        sys.exit(1)

# Create the perfect sequence of numbers we expect (e.g., 1, 2, 3, ..., 264).
expected_sequence = set(range(1, nr_of_expected_images + 1))
found_set = set(found_numbers)

if found_set == expected_sequence:    
    print(f"OK: Found a perfect image sequence from 1 to {nr_of_expected_images}.")
else:   
    missing_numbers = sorted(list(expected_sequence - found_set))
    unexpected_numbers = sorted(list(found_set - expected_sequence))
    print("ERROR: The image sequence is not correct. There are gaps or unexpected files.")  
   
    if missing_numbers:
        
        first_missing = missing_numbers[0]
        print(f"The first missing number in the sequence is: {first_missing:03d}")
        print(f"Hint: Check for a missing file, for example 'img_{first_missing:03d}.tiff'.")
    
    if unexpected_numbers:
        
        print(f"Found unexpected numbers: {unexpected_numbers}")
        print("Hint: This could be caused by duplicate numbers or files numbered beyond the expected range.")
        
    sys.exit(1)





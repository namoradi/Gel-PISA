# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 9 OF 9
#
# Script: extract_particles.py
# Description:
# As the final step in the pipeline, this script extracts each detected
# particle from the full-color mosaic. Using the binary mask, it isolates
# each particle from its neighbors against a clean white background and saves
# it as a separate image, ready for quantitative analysis. The resulting
# image files are sorted by partilce size (in pixels) and saved in a new 'crops' directory.
# --------------------------------------------------------------------------- #

import os
import numpy as np
import cv2
import json
import shutil 

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
particle_min_size= variables["particle_min_size"]
cup_radius= variables["cup_radius"]
cup_area=np.pi*cup_radius**2

# Read inputimages 
img_color_name =   '../outputs/img_stitched_color.tiff'
img_binary_name =   '../outputs/img_binary_final.tiff'

img_color = cv2.imread(img_color_name, cv2.IMREAD_UNCHANGED)
img_binary = cv2.imread(img_binary_name, cv2.IMREAD_UNCHANGED)
img_binary2=255-img_binary

# Determines particle contours 
contours, hierarchy = cv2.findContours(img_binary2, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) # This includes inner child countours! we need to remove them !

# Flatten hierarchy
hierarchy_flat = np.squeeze(hierarchy)

areas = [cv2.contourArea(c) for c in contours]
largest_idx = np.argmax(areas) # index of the largest contour

particle_contours = []

if areas[largest_idx]> cup_area: # case 1: The largest contour is the image border (edge).
    for i, (cnt, h) in enumerate(zip(contours, hierarchy_flat)):
        parent_index = int(h[3])
        # Ignore the largest contour (image border)
        # Keep all contours whose parent is the image border 
        if parent_index == largest_idx:  
            particle_contours.append(cnt)
else: # case 2: The largest contour is a particle.
    for i, (cnt, h) in enumerate(zip(contours, hierarchy_flat)):
        parent_index = int(h[3])
        if parent_index == -1: # Keep all  top-level contours (those who have no parent) 
            particle_contours.append(cnt)
             
print("======================")
print(f"Number of detected particles (of all sizes): {len(particle_contours)}")

# Sort contours by area descending
cnts_sorted = sorted(particle_contours, key=cv2.contourArea, reverse=True)
    
# Create the "crops" directory
dirPath = "../outputs/crops"

try:
    if os.path.exists(dirPath):
       shutil.rmtree(dirPath, ignore_errors=True)
       print(f"Clearing existing directory: {dirPath}")
    os.mkdir(dirPath)
    print(f"Creating new directory: {dirPath}")
except OSError:
    print(f"[ERROR] Failed to create directory {dirPath}")

# Extracts  particles 
par_ind = 0
img_cont_col=img_color.copy()
count=[]
print("Extracting particles...")
for contourI in cnts_sorted :
 
        area = cv2.contourArea(contourI)
        area = area
        dim = np.sqrt(4* area/np.pi) # equivalent circular diameter (ECD) 
        
        if dim > particle_min_size :
        
            par_ind = par_ind +1
            dim=int(round(dim))
            x, y, w, h = cv2.boundingRect(contourI) 
            Rec = img_color[y:y+h, x:x+w]
            translated_contour = contourI - (x, y) 
            mask = np.zeros((h, w), dtype="uint8")     
            cv2.drawContours(mask, [translated_contour], -1, 255, -1) # Use -1 for cv2.FILLED
            rec = cv2.bitwise_and(Rec, Rec, mask=mask)
            rec[rec == 0] = 255 
            # Save the final results
            name = dirPath+ '/P' + str(par_ind) +'_ECD_'+ str(dim) + '.tiff'
            cv2.imwrite(name, rec)


    

      


















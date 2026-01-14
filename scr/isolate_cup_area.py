# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 8 OF 9
#
# Script: isolate_cup_area.py
# Description:
# Given the fitted cup rim coordinates from the previous step, this script isolates
# the mosaic to the cup's boundary and creates a binary mask for particle detection.
# Refer to the User Guide in the "docs" directory for more details.
# --------------------------------------------------------------------------- #

import numpy as np
import cv2
import json

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
cup_center= variables["cup_center"]
cup_radius= variables["cup_radius"]
rim_width= variables["rim_width"]

# Circle parameters
cx=cup_center[0]
cy=cup_center[1]
center = (cx,cy)
radius = cup_radius

# Read image.
img_clean_name =  '../outputs/img_stitched_clean.tiff'
img_clean = cv2.imread(img_clean_name, cv2.IMREAD_UNCHANGED)
img_clean_color = cv2.cvtColor(img_clean, cv2.COLOR_GRAY2BGR)

# Draw fitted circle (B, G, R) on the image.
cv2.circle(img_clean_color, center, radius, (0, 0, 255), 30)

print("======================")
print(" Creating the isolated cup area image...") 

# Isolate the circular cup area.
Y, X = np.ogrid[:img_clean.shape[0], :img_clean.shape[1]]
mask = (X - int(cx))**2 + (Y - int(cy))**2 <= radius**2
img_clean_color[~mask] = 255
cv2.imwrite("../outputs/img_cup_isolated.tiff", img_clean_color) 

print(" Creating the final binary mask image...")

# Generate a binary mask of all detected particles "within" the circular cup boundary (the cup's rim is removed)
r_cut=radius -rim_width
mask_crop = (X - int(cx))**2 + (Y - int(cy))**2 <= r_cut**2
img_clean_cup_interior = img_clean.copy()
img_clean_cup_interior[~mask_crop] = 255  
img_blur  = cv2.GaussianBlur(img_clean_cup_interior, (5,5), sigmaX=3, sigmaY=3, borderType = cv2.BORDER_DEFAULT)
img_binary = cv2.adaptiveThreshold(img_blur,255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 501,11)
img_binary_fianl = 255 -img_binary

cv2.imwrite("../outputs/img_binary_final.tiff", img_binary_fianl)


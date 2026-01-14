# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 7 OF 9
#
# Script: fit_cup_rim.py
# Description:
# This script identifies the five largest contours in the clean mosaic (stitched) image 
# and fits a circle to the contour corresponding to the gel-cup rim. By default, it
# assumes the rim is the largest contour found (rim_contour_ind=0).
# A plot of these contours is saved as 'largest_contours.png'. The user must
# visually inspect this plot to confirm that the default selection is correct.
# If another contour better represents the rim, the 'rim_contour_ind' value
# in the configuration must be changed accordingly before proceeding.
# The script prints the radius and center coordinates of the fitted circle, which are 
# required inputs for the next step.
# Refer to othe User Guide in the "docs" directory for more details. 
# --------------------------------------------------------------------------- #

import numpy as np
import cv2
from matplotlib import pyplot as plt
import json
from skimage.measure import CircleModel, ransac

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
rim_contour_ind= variables["rim_contour_ind"] # # the index of contour to be plotted  (it is one of the biggest countours)

# Read image.
img_clean_name =   '../outputs/img_stitched_clean.tiff'
img_clean = cv2.imread(img_clean_name, cv2.IMREAD_UNCHANGED)

# Create a mask of particels 
kernel = np.ones((5,5),np.uint8)
img_blur  = cv2.GaussianBlur(img_clean, (5,5), sigmaX=3, sigmaY=3, borderType = cv2.BORDER_DEFAULT)
ret1, img_binary = cv2.threshold(img_blur , 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
img_binary = 255 -img_binary
mask = np.zeros(img_binary.shape, dtype="uint8")

# Find contours. 
xl = img_clean.shape[1] 
yl = img_clean.shape[0] 
contours, hierarchy = cv2.findContours(img_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) # this includes inner child countours!
cnts = sorted(contours, key=cv2.contourArea, reverse=True)

# Plot 5 largest detected contours.
color=['gray','g','blue','m','black']
fig, ax = plt.subplots(figsize=(8,8)) 
for i in range (0,5):   
    
    x_data =cnts[i][:,0,0]
    y_data =cnts[i][:,0,1]    
    ax.plot(x_data,y_data ,'-',color=color[i], label='ind = '+str(i)) 
    
ax.set_title("Five Largest Contours Identified in the Image")
ax = plt.gca()  
ax.invert_yaxis()    
ax.set_xlabel("X Coordinate (pixels)")
ax.set_ylabel("Y Coordinate (pixels)")
ax.axis('equal')
plt.legend()
plt.savefig("../outputs/rim_check_contours.png", dpi=400)


# Function to fit a circle to the cup boundary.
def fit_circle_robust(x_coords, y_coords):
    
    points = np.column_stack([x_coords, y_coords]) #Format the data into a (N, 2) NumPy array.
    model_robust, inliers = ransac(
        points, 
        CircleModel,             # CircleModel() is the model we are trying to fit.
        min_samples=3,           # A circle is defined by at least 3 points.
        residual_threshold=5,    # This is a CRITICAL parameter to tune, should be a few pixels. 
        max_trials=100           #  The number of random samples to try.
    ) 
    if model_robust is None:
        print("Warning: RANSAC failed to find a circle model.")
        return None, None, None
    center_x, center_y, radius = model_robust.params # Extract the parameters from the best model 
    return center_x, center_y, radius


# Get contour data.
x_data =cnts[rim_contour_ind][:,0,0]
y_data =cnts[rim_contour_ind][:,0,1]

# Fit the rim contour to a circle.
cx, cy, radius = fit_circle_robust(x_data, y_data)
cx=int(round(cx))
cy=int(round(cy))
radius=int(round(radius))

font = {'family': 'serif',
        'weight': 'normal',
        'size': 14
  }
plt.rc('font', **font)

if cx is not None:
    # Print fit results.
    print("======================")
    print("Fit Results:")
    print(f"  Center: ({cx}, {cy})")
    print(f"  Radius: {radius} (pixels)")
    # Plot the fitted circle overlaid on the original rim contour data.
    plt.figure(figsize=(8, 8))
    plt.scatter(x_data, y_data, c='gray', s=100, label='Contour Data')
    fit_circle = plt.Circle((cx, cy), radius, color='red', fill=False, linewidth=2, label='RANSAC Fit')
    plt.gca().add_patch(fit_circle)  
    ax = plt.gca()  
    ax.invert_yaxis() 
    plt.legend()
    plt.title("Circular Fit to the Gel-Cup Rim Contour")
    plt.xlabel("X Coordinate (pixels)")
    plt.ylabel("Y Coordinate (pixels)")
    plt.axis('equal')
    plt.savefig("../outputs/fitted_cup_rim.png", dpi=400)


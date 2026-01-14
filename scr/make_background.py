# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 3 OF 9
#
# Script: make_background.py
# Description:
# Reconstructs a single grayscale background image for each column of gel-cup area sections (y-direction).
# For a detailed explanation of the methodology, please see the User Guide in the "docs" directory.
# --------------------------------------------------------------------------- #

import os
import sys
import cv2
import glob 
import numpy as np
import json
from pprint import pprint
import shutil

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
nr_focal_depths=variables["nr_focal_depths"]
nr_sections_along_x= variables["nr_sections_along_x"]
nr_sections_along_y=variables["nr_sections_along_y"]

# Read considered images for each column of sections.   
background_list = []
for i in range(nr_sections_along_x):
    col_nr_name = 'col_' + str(i + 1)
    col = variables[col_nr_name]
    if not col:  # check if list is empty
        print(f" Error : {col_nr_name} in configuration.txt is empty")
        sys.exit()  
    background_list.append(col)
print('Sections in each column used to generate the background image:')
pprint ( background_list)

filePath ="../images"
fileList = list()
fileDir = filePath + '/*.tiff'
for file in glob.glob(fileDir):
    fileList.append(file)   
fileList.sort() 
noOfFiles = len(fileList)
print("Number of *.tiff files read: ", noOfFiles)
enumerate(fileList)
  
# Create the "imgs-bg" directory to store generated background images  
dirPath = '../outputs/imgs-bg'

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

# Generate the background images. 
bg_made=[]
for c in range (len(background_list)) :
    enumerate(background_list[c])
    images_list = [] 
    
    # Group all Z-stack images per column (of sections) for background generation 
    for i in range(len(background_list[c])):
        
      print ('Image number', background_list[c][i],':' )
      for depth in range (0, nr_focal_depths):  # Include all Z-stack images for each section
        
          img = fileList[background_list[c][i]+depth-1] 
          print ("Reading in file {}".format(img))
          images_list.append(cv2.cvtColor(cv2.imread(img),cv2.COLOR_BGR2GRAY))
      
    images_list=np.asarray(images_list)
    xl=images_list[0].shape[0]
    yl=images_list[0].shape[1]
    background=np.full((xl,yl),255)
    
    progress=-1
    
    for nx in range (xl):
        if (nx ) % (xl // 10) == 0:
            progress=progress+1
            print('{:2.1f} %  of image beckground #{:} (out of {:}) is done'.format(progress*10,c+1,len(background_list)))
        for ny in range (yl):
             background[nx,ny]=max(images_list[:,nx,ny]) # The brightest pixel value is selected.

    image_uint8 = background.astype(np.uint8)
    bg_made.append(image_uint8)
    fileName = dirPath+'/bg_c'+ str(c+1)+ '.tiff' 
    cv2.imwrite(fileName, image_uint8)
        



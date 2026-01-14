# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 6 OF 9
#
# Script: stitch.py
# Description: 
# Using the pre-determined overlap values, this script stitches all stacked and background-corrected
# images separately into a single, seamless mosaic of the entire gel-cup area
# For the details, refer to the User Guide in the "docs" directory.
# --------------------------------------------------------------------------- #

import numpy as np
import cv2
import json

# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
scale_percent= variables["scale_percent"] 
nr_focal_depths=variables["nr_focal_depths"]
nr_sections_along_x= variables["nr_sections_along_x"]
nr_sections_along_y=variables["nr_sections_along_y"]
x_overlap_column=variables["x_overlap_column"]
y_overlap_column=variables["y_overlap_column"]
x_overlap_row=variables["x_overlap_row"]
y_overlap_row =variables["y_overlap_row"]
x_overlap_column=np.asarray(x_overlap_column)
y_overlap_column=np.asarray(y_overlap_column)
x_overlap_row=np.asarray(x_overlap_row)
y_overlap_row=np.asarray(y_overlap_row)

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

Nx=len(image_id_number)
Ny=len(image_id_number[0])

imgs = []
imgs2 = []

# Read input images. 
filePath ="../outputs/imgs-clean"
filePath2 ="../outputs/imgs-stacked"
clahe = cv2.createCLAHE(clipLimit=0.5, tileGridSize=(8,8))

fileList = list()

for j in range (len(image_id_number)):    
    
    imgs_tem=[]
    imgs_tem2=[]
    
    for i in range (len(image_id_number[j])):    
        
        fileName= filePath+'/img_clean_denoised_' + image_id_number[j][i] +'.tiff'
        fileName2= filePath2+'/img_stacked_' + image_id_number[j][i] +'.tiff'
        print ('Reading ', fileName)
        print ('Reading ', fileName2)
        img = cv2.imread(fileName, cv2.IMREAD_GRAYSCALE)
        img = cv2.dilate(img, None, iterations=1)
        img = clahe.apply(img)
        img2 = cv2.imread(fileName2, cv2.IMREAD_UNCHANGED)
        imgs_tem.append(img)
        imgs_tem2.append(img2)
      
    imgs.append(imgs_tem) 
    imgs2.append(imgs_tem2) 
      
rows = imgs[0][0].shape[0] 
cols = imgs[0][0].shape[1] 

# Scale overlap parameters (column-wise).
y_overlap_column=int(100/scale_percent)*y_overlap_column
x_overlap_column=int(100/scale_percent)*x_overlap_column
cut_top=(y_overlap_column/2).astype(int)
cut_bottom=y_overlap_column-cut_top
ct_end=cut_top[-1]
cut_top=np.insert(cut_top,len(cut_top),ct_end) # Number of boundaries is one less than the number of images
cb_start=cut_bottom[0]
cut_bottom=np.insert(cut_bottom,0,cb_start)

# Scale overlap parameters (row-wise).
x_overlap_row=int(100/scale_percent)*x_overlap_row
y_overlap_row=int(100/scale_percent)*y_overlap_row
cut_left =(x_overlap_row/2).astype(int)
cut_right= x_overlap_row-cut_left
cl_start=cut_left[0]
cut_left=np.insert(cut_left,0,cl_start)
cr_end=cut_right[-1]
cut_right=np.insert(cut_right,len(cut_right),cr_end)

# Calculate dimensions for the final stitched image.
y_size_p = Ny*rows - sum (y_overlap_column) + sum (y_overlap_row)
x_size_p = Nx*cols - sum (x_overlap_row) + sum (x_overlap_column)
img_shapes= np.ones((Nx,Ny,2 ),dtype=int)
img_stitched_p= np.ones((y_size_p,x_size_p ),dtype=np.uint8)*255     # For clean image
img_stitched_p2= np.ones((y_size_p,x_size_p,3 ),dtype=np.uint8)*255    # For color imgae

# Stitch all section images into a final mosaic, correcting for their overlaps. 
for j in range (len(image_id_number)): 
        
    print(f"Creating mosaic column {j + 1} of {len(image_id_number)}...")
    for i in range (len(image_id_number[j])-1,-1,-1):
               
        jj1_p = cut_top[i]
        jj2_p = cut_bottom[i]
        ii1_p = cut_left[j] 
        ii2_p = cut_right[j]   
        imt=imgs[j][i]
        imt2=imgs2[j][i]
        imt_p=imt[jj1_p:-jj2_p,ii1_p:]
        imt_p2=imt2[jj1_p:-jj2_p,ii1_p:]
        x0_p=imt_p.shape[0]
        y0_p=imt_p.shape[1]
        img_shapes[j,i,0]=imt_p.shape[0]
        img_shapes[j,i,1]=imt_p.shape[1]
       
        if j == 0 and i == (Ny-1):
            
           j1_p = cut_top[-1] # since i = Nx-1
           j2_p = j1_p + x0_p 
           i1_p = cut_left[0]+sum(img_shapes[0:j,i,1])+ sum(x_overlap_column[0:i]) 
           i2_p = i1_p + y0_p
           img_stitched_p[j1_p:j2_p, i1_p:i2_p]=imt_p
           img_stitched_p2[j1_p:j2_p, i1_p:i2_p,]=imt_p2
       
        else:
            
           j1_p = cut_top[-1]+ sum(img_shapes[j,(i+1):,0]) + sum(y_overlap_row[0:j])
           j2_p = j1_p + x0_p   
           i1_p = cut_left[0]+sum(img_shapes[0:j,i,1])+ sum(x_overlap_column[0:i]) - sum (cut_right[0:j])
           i2_p = i1_p + y0_p 
           img_stitched_p[j1_p:j2_p, i1_p:i2_p]=imt_p
           img_stitched_p2[j1_p:j2_p, i1_p:i2_p,]=imt_p2

# Save the stitched images. 
cv2.imwrite('../outputs/img_stitched_clean.tiff',img_stitched_p)
cv2.imwrite('../outputs/img_stitched_color.tiff',img_stitched_p2)
img_gray = cv2.cvtColor(img_stitched_p2, cv2.COLOR_BGR2GRAY)
cv2.imwrite('../outputs/img_stitched_gray.tiff',img_gray)
print ('========================================')   
print (' Size of stitched images is : ',img_stitched_p.shape[0], ' * ', img_stitched_p.shape[1], ' (pixels)')       


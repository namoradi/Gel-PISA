# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 5 OF 9
#
# Script: concatenate.py
# Description:
# Generates two visual cross-sections (one along x, one along y) by
# concatenating the gray-scale stacked images from the middle row and
# middle column of the imaging grid.
# These images facilitate the  measurement of overlap between adjacent 
# sections, a crucial step for accurate stitching. 
# The methodology for  measuring these overlaps is 
# detailed in the User Guide located in the "docs" directory.
# --------------------------------------------------------------------------- #

import cv2
import json
    
# Read the relevant parameters from the configuration.txt file. 
with open('../configuration.txt') as f:
    variables = json.load(f)
nr_focal_depths=variables["nr_focal_depths"]
nr_sections_along_x= variables["nr_sections_along_x"]
nr_sections_along_y=variables["nr_sections_along_y"]
scale_percent= variables["scale_percent"]

clahe = cv2.createCLAHE(clipLimit=0.5, tileGridSize=(8,8))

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
print ('Number of sections along y is :', Ny, ' and along x is : ', Nx) 

i_middle_col =int ((Nx-1)/2)
j_middle_row =int ((Ny-1)/2) 


col_lables=image_id_number[i_middle_col][:]  # list of image indices from the middle column
row_lables= [row[j_middle_row] for row in image_id_number] # list of image indices from the middle row


col_imgs = [] # list of images from middle column 
row_imgs = [] # list of images from middle row



filePath ="../outputs/imgs-stacked"
fileList = list()

for j in range (Nx):
    fileName= filePath+'/img_stacked_' + row_lables[j] +'.tiff'
    print ('Reading ', fileName)
    img = cv2.imread(fileName, cv2.IMREAD_GRAYSCALE)
    img = cv2.dilate(img, None, iterations=1)
    img = clahe.apply(img)
    if scale_percent != 100:
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        dim = (width, height)
    # Resize image
        resized_img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
    elif  scale_percent == 100: 
        resized_img=img
    row_imgs.append(resized_img)
 
for i in range (Ny):
    fileName= filePath+'/img_stacked_' + col_lables[i] +'.tiff'
    print ('Reading ', fileName)
    img = cv2.imread(fileName, cv2.IMREAD_GRAYSCALE)
    img = cv2.dilate(img, None, iterations=1)
    img = clahe.apply(img)

    if scale_percent != 100:
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        dim = (width, height)
    # Resize image
        resized_img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
    elif  scale_percent == 100: 
        resized_img=img
    col_imgs.append(resized_img)
        
if scale_percent != 100:
    print(f"INFO: For concatenation, input images were scaled to {scale_percent}% of their original width and height.")
elif scale_percent == 100:   
    print("For concatenation, the full-size input images were used.")
    
# Concatenate along x  (row).
concatenated_row = cv2.hconcat(row_imgs)
cv2.imwrite('../outputs/row_concatenated.tiff', concatenated_row)

# Concatenate along y (column).
concatenated_col = cv2.vconcat(list(reversed(col_imgs)))
cv2.imwrite('../outputs/column_concatenated.tiff', concatenated_col)


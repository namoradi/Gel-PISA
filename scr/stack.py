# --------------------------------------------------------------------------- #
#         Gel-trap Particle Image Size Analyzer (Gel-PISA)                    #
# --------------------------------------------------------------------------- #
# Version: 2026.1
# Author: N. Moradi
# Alfred-Wegener-Institut (AWI) Helmholtz Centre for Polar and Marine Research, Bremerhaven, Germany
# --------------------------------------------------------------------------- #
# WORKFLOW STEP 2 OF 9
#
# Script: stack.py
# Description:
# This script generates a single, all-in-focus composite image from each Z-stack of input images for 
# each section, saving the results to a new "imgs-stacked" directory. It employs a well-established 
# focus stacking approach that first aligns the source images and then uses a Laplacian pyramid fusion
# to combine only the sharpest pixels into the final composite.
# This implementation is a custom adaptation of publicly available focus 
# stacking algorithms,refactored and tuned for this application
# For usage tips please refer to the User Guide in the "docs" directory.
# --------------------------------------------------------------------------- #

import cv2
import numpy as np
import os
import glob 
import json
from pathlib import Path
import shutil

# FORCE CPU MODE to stop startup lag
cv2.setUseOptimized(True)
cv2.ocl.setUseOpenCL(False)

class Stacker:
    
    # Helper functions for image I/O and SIFT feature initialization
    def __init__(self):
        self.detector = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher()
    # Read imput images and ensure 3 channels (BGR).    
    def read_image(self, path):
        print(f"Reading {path}...")
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Could not read {path}")       
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
        return img.astype(np.float32)
    
    
    # Align the images for each section (SIFT Features method).
    def align_images_constrained(self, base_img, img_to_align):
  
        # Downscale for calculation. 
        h, w = base_img.shape[:2]
        scale = 2000 / max(h, w)
        if scale > 1: scale = 1
        
        dims = (int(w * scale), int(h * scale))
        base_small = cv2.resize(base_img, dims).astype(np.uint8)
        align_small = cv2.resize(img_to_align, dims).astype(np.uint8)
        gray_base = cv2.cvtColor(base_small, cv2.COLOR_BGR2GRAY)
        gray_align = cv2.cvtColor(align_small, cv2.COLOR_BGR2GRAY)
        # Identify keypoints and generates a descriptor for each one.
        kp1, des1 = self.detector.detectAndCompute(gray_base, None)
        kp2, des2 = self.detector.detectAndCompute(gray_align, None)
        
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            print("   [!] Alignment failed (no features). Using original.")
            return img_to_align
        
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good = []
        
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        if len(good) < 5:
            print("   [!] Alignment failed (no matches). Using original.")
            return img_to_align

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        # Find optimal 2D similarity transformation from a set of matched keypoints.
        M, inliers = cv2.estimateAffinePartial2D(dst_pts, src_pts)
        
        if M is None:
            return img_to_align

        # Apply to full resolution
        M_full = M.copy()
        M_full[0, 2] /= scale
        M_full[1, 2] /= scale
        
        aligned_img = cv2.warpAffine(
            img_to_align, M_full, (w, h), 
            flags=cv2.INTER_LINEAR, 
            borderMode=cv2.BORDER_CONSTANT, 
            borderValue=(0,0,0)
        )
        print("   -> Aligned successfully.")
        return aligned_img
    
    
    # Build Gaussian and Laplacian pyramid (big -> small).
    def get_laplacian_pyramid(self, img, levels=6):
        
        gaussian = [img]
        for _ in range(levels):
            gaussian.append(cv2.pyrDown(gaussian[-1]))
    
        laplacian = []
        for i in range(levels):
            
            # Upsample the smaller layer to match current layer.
            GE = cv2.pyrUp(gaussian[i + 1])
            h, w = gaussian[i].shape[:2]
            if GE.shape[:2] != (h, w):
                GE = cv2.resize(GE, (w, h))
            
            # Calculate difference.
            L = cv2.subtract(gaussian[i], GE)
            laplacian.append(L)
  
        laplacian.append(gaussian[-1])
        
        return laplacian
    
    # Rebuilds the full-resolution image by adding the detail layers back to the base image, level by level.
    def reconstruct(self, pyramid):
       
        img = pyramid[-1]
        
        for i in range(len(pyramid) - 2, -1, -1):
            
            img = cv2.pyrUp(img)
            detail_layer = pyramid[i]
            # Force size match.
            h, w = detail_layer.shape[:2]
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
                
            img = cv2.add(img, detail_layer)
            
        return img
    
    # Fuse pyramids.
    def fuse_pyramids(self, pyramids):
        fused = []
        print("Fusing layers...")
        # Iterate through every level (level 0 = full res.).
        for level in range(len(pyramids[0])):
            
            layers = np.array([p[level] for p in pyramids])
            energy = np.sum(np.abs(layers), axis=3)
            # Select best pixels
            max_idx = np.argmax(energy, axis=0)
            m, n = layers[0].shape[:2]
            I, J = np.ogrid[:m, :n]
            fused.append(layers[max_idx, I, J])
            
        return fused
    
    # Generate a single, all-in-focus composite image from a list of input image paths. 
    def stack(self, image_paths, output_path):
     
        images = [self.read_image(p) for p in image_paths]
        # mid_idx gives the middle of image series as the base.
        mid_idx = len(images) // 2  
        anchor = images[mid_idx]
        aligned_images = []
        print(f"Aligning {len(images)} images (Anchor (base) is image #{mid_idx+1})...")
    
        for i, img in enumerate(images):
            if i == mid_idx:
                # The base doesn't move
                aligned_images.append(img)
            else:
                # Align other images to the base
                aligned_images.append(self.align_images_constrained(anchor, img))
      
        print("Building Pyramids (Decomposing details)...")
        pyramids = [self.get_laplacian_pyramid(img, levels=6) for img in aligned_images]
        # 'levels=6' is good. 
        # NOTE: If your computer crashes (runs out of RAM) with 5+ images, change levels=6 to levels=4.
        fused = self.fuse_pyramids(pyramids)
        print("Reconstructing to Full Resolution...")
        result = self.reconstruct(fused)
        # Convert float32 (0.0 to 255.0) back to uint8 (0 to 255 integers) for saving
        result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
        print(f"Saving to {output_path}...")
        cv2.imwrite(output_path, result_uint8)
    
# Extracts and validates the number part from a filename.
def get_img_number_from_path(path: str) :

    p = Path(path)
    stem = p.stem 
    parts = stem.split('_')

    if len(parts) < 2:
        raise ValueError(
            f"Filename format is invalid for '{stem}'. "
            "Expected an '_' separator before the number part."
        )
    number_part = parts[-1]
    
    if not number_part.isdigit():
        raise ValueError(
            f"Filename format is invalid for '{stem}'. "
            f"The part after the last '_' ('{number_part}') is not a valid number."
        )
    if len(number_part) < 3:
        raise ValueError(
            f"Filename format is invalid for '{stem}'. "
            f"The number part ('{number_part}') must be at least 3 characters long."
        )

    return number_part

# Groups a list of filenames into sublists for each section.
def group_imgs_for_zstack(file_list: list[str], group_size: int):

    total_files = len(file_list)
    
    if total_files % group_size != 0:
        raise ValueError("the number of images are not correct !")
        
    grouped_list = []
    
    for i in range(0, total_files, group_size):
     
        chunk = file_list[i : i + group_size]
        grouped_list.append(chunk)

    return grouped_list

# Run the end-to-end stacking process.
if __name__ == "__main__":
    
    print("Preparing for image stacking... ")
    
    with open('../configuration.txt') as f:
        variables = json.load(f)
        
    nr_focal_depths= variables["nr_focal_depths"] 
    fileList = list()
    # Folder of input images
    filePath ="../images/"  
    filePathFull  = filePath + 'img*.tiff'
    for file in glob.glob( filePathFull):
        fileList.append(file)
    fileList.sort() # now all files are in the list with path and sorted increasing
    noOfFiles = len(fileList)
    print("Number of *.tiff files read: ", noOfFiles)
    enumerate(fileList)
    
    imgs_zstack_list=group_imgs_for_zstack(fileList,nr_focal_depths)

    # Create the "imgs-stacked" directory     
    dirPath = '../outputs/imgs-stacked/'
    try:
        if os.path.exists(dirPath):
           shutil.rmtree(dirPath, ignore_errors=True)
           print(f"Clearing existing directory: {dirPath}")
        os.mkdir(dirPath)
        print(f"Creating new directory: {dirPath}")
    except OSError:
        print(f"[ERROR] Failed to create directory {dirPath}")   
         
    for f in imgs_zstack_list: 
     
        inputImages =  f
        ind=get_img_number_from_path(f[0])
        
        outputImage = dirPath+'img_stacked_'+ind+'.tiff'
    
        if all(os.path.exists(f) for f in inputImages):
            stacker = Stacker()
            stacker.stack(inputImages, outputImage)
        else:
            print("Error: Images not found.")
        
        
        
        
        
        
        



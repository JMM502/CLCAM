#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Worm Image Standardization Script (Fixed Pixel Sampling)

Process:
1. Compute template from TRAIN_BASE training set:
     - L_template: median of all worm centerline lengths
     - W_template[i]: median width at each corresponding position
2. For each subset (train, valid, test):
   - For each image, resample centerline to L_template points
   - At each point position, extract stripe according to W_template[i]
   - Scale stripe to template width
   - Center placement on BG_SIZE×BG_SIZE black background and save
"""

import os
import glob
import cv2
import numpy as np
import logging
from tqdm import tqdm
from scipy.interpolate import interp1d
from scipy.ndimage import binary_fill_holes

# ========== Configuration Section ==========
TRAIN_BASE     = r"D:\class2\lifespan\day3\train"
VALID_BASE     = r"D:\class2\lifespan\day3\valid"
TEST_BASE      = r"D:\class2\lifespan\day3\test"
SUBDIR_NAMES   = ["short", "long"]
IMAGE_SUBFOLDER= "straighten"
OUT_DIR        = "std_by_template_all_splits"
MASK_TH        = 0     # grayscale > MASK_TH considered as worm
BG_SIZE        = 900   # output canvas size
MIN_AREA       = 100   # minimum contour area filter
# ==========================================

def setup_logging():
    os.makedirs(OUT_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(OUT_DIR, "processing.log")),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()

def create_output_dirs():
    """Create output directories for train/valid/test each with short/long subdirectories"""
    for split in ["train", "valid", "test"]:
        for sub in SUBDIR_NAMES:
            out_path = os.path.join(OUT_DIR, split, sub)
            os.makedirs(out_path, exist_ok=True)

def robust_mask(img, th=MASK_TH):
    """Generate high-quality binary mask"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, binary = cv2.threshold(gray, th, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k)
    return binary_fill_holes(cleaned).astype(np.uint8) * 255

def precise_worm_geometry(mask):
    """Extract worm centerline geometry information: returns rows, xcs, widths"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, None
    main = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(main) < MIN_AREA:
        return None, None, None

    y_min, y_max = np.min(main[:,:,1]), np.max(main[:,:,1])
    rows, xcs, widths = [], [], []
    for y in range(int(y_min), int(y_max)+1):
        xs = []
        # Find intersection points between each edge and horizontal line y
        for i in range(len(main)):
            (x1,y1), (x2,y2) = main[i,0], main[(i+1)%len(main),0]
            if min(y1,y2) <= y <= max(y1,y2) and y1!=y2:
                xi = x1 + (x2-x1)*(y-y1)/(y2-y1)
                xs.append(xi)
        if xs:
            xmin, xmax = min(xs), max(xs)
            rows.append(y)
            xcs.append((xmin+xmax)/2)
            widths.append(xmax-xmin)
    if len(rows)<2:
        return None, None, None
    return np.array(rows), np.array(xcs), np.array(widths)

def compute_template(train_paths):
    """Compute L_template, W_template, W_max from training set"""
    lengths, geoms = [], []
    for p in tqdm(train_paths, desc="Collecting geometry info"):
        img = cv2.imread(p)
        if img is None: continue
        mask = robust_mask(img)
        rows,xcs,wds = precise_worm_geometry(mask)
        if rows is None: continue
        lengths.append(len(rows))
        geoms.append((rows,xcs,wds))

    if not geoms:
        raise RuntimeError("Unable to extract any worm geometry from training set")

    L_template = int(np.median(lengths))
    logging.info(f"Template length L_template = {L_template}")

    width_bins = [[] for _ in range(L_template)]
    t_tgt = np.linspace(0,1,L_template)
    for rows,xcs,wds in geoms:
        t_orig = np.linspace(0,1,len(rows))
        interp_w = interp1d(t_orig, wds, kind='linear',
                            bounds_error=False, fill_value="extrapolate")
        w_interp = interp_w(t_tgt)
        for i,w in enumerate(w_interp):
            if w>0:
                width_bins[i].append(w)

    W_template = np.zeros(L_template, dtype=np.float32)
    for i, samples in enumerate(width_bins):
        if samples:
            W_template[i] = np.median(samples)
        else:
            # If no samples at certain position, use overall median
            all_w = np.concatenate(width_bins)
            W_template[i] = np.median(all_w)

    W_max = int(np.ceil(W_template.max()))
    logging.info(f"Maximum template width W_max = {W_max}")

    return L_template, W_template, W_max

def standardize_worm(img, L_template, W_template, W_max):
    """Perform template sampling + scaling + background centering on single image"""
    mask = robust_mask(img)
    rows,xcs,wds = precise_worm_geometry(mask)
    if rows is None:
        return None

    t_orig = np.linspace(0,1,len(rows))
    interp_y = interp1d(t_orig, rows, kind='linear', fill_value="extrapolate")
    interp_x = interp1d(t_orig, xcs,  kind='linear', fill_value="extrapolate")
    interp_w = interp1d(t_orig, wds,  kind='linear', fill_value="extrapolate")
    t_tgt = np.linspace(0,1,L_template)
    y_s = interp_y(t_tgt); x_s = interp_x(t_tgt); w_s = interp_w(t_tgt)

    worm_std = np.zeros((L_template, W_max, 3), dtype=np.uint8)
    for i in range(L_template):
        y, xc, w_orig = y_s[i], x_s[i], w_s[i]
        w_tgt = W_template[i]
        if np.isnan(y) or np.isnan(xc) or w_orig<=0 or w_tgt<=0:
            continue

        x0 = max(0, int(xc - w_orig/2))
        x1 = min(img.shape[1], int(xc + w_orig/2))
        if x1<=x0:
            continue

        y0, y1 = int(np.floor(y)), int(np.ceil(y))
        stripe0 = img[y0, x0:x1] if 0<=y0<img.shape[0] else None
        stripe1 = img[y1, x0:x1] if 0<=y1<img.shape[0] else None
        if stripe0 is None and stripe1 is None:
            continue

        # Convert to shape (1, w, 3)
        if stripe0 is not None:
            stripe0 = stripe0[np.newaxis]
        if stripe1 is not None:
            stripe1 = stripe1[np.newaxis]
        alpha = y - np.floor(y)
        if stripe0 is not None and stripe1 is not None:
            stripe = (1-alpha)*stripe0 + alpha*stripe1
        else:
            stripe = stripe0 if stripe0 is not None else stripe1

        stripe = np.round(stripe).astype(np.uint8)
        w_tgt_i = max(1, int(round(w_tgt)))
        stripe_r = cv2.resize(stripe, (w_tgt_i,1), interpolation=cv2.INTER_LINEAR)
        stripe_r = stripe_r.squeeze(axis=0)  # (w_tgt_i,3)

        xs = (W_max - w_tgt_i)//2
        xe = xs + w_tgt_i
        worm_std[i, xs:xe] = stripe_r

    # Embed into 900×900 black background
    bg = np.zeros((BG_SIZE, BG_SIZE, 3), dtype=np.uint8)
    y0 = (BG_SIZE - L_template)//2
    x0 = (BG_SIZE - W_max)//2
    bg[y0:y0+L_template, x0:x0+W_max] = worm_std
    return bg

def main():
    logger = setup_logging()
    create_output_dirs()

    # 1. Use only TRAIN_BASE to generate template
    train_paths = []
    for sub in SUBDIR_NAMES:
        train_paths += glob.glob(os.path.join(
            TRAIN_BASE, sub, IMAGE_SUBFOLDER, '*'))
    logger.info(f"Found {len(train_paths)} training images")

    L_template, W_template, W_max = compute_template(train_paths)
    np.save(os.path.join(OUT_DIR, "template.npy"), {
        'length': L_template,
        'widths': W_template,
        'max_width': W_max
    })

    # 2. Sequentially standardize train/valid/test subsets
    split_bases = {
        "train": TRAIN_BASE,
        "valid": VALID_BASE,
        "test" : TEST_BASE
    }
    for split, base_dir in split_bases.items():
        for sub in SUBDIR_NAMES:
            in_dir  = os.path.join(base_dir, sub, IMAGE_SUBFOLDER)
            out_dir = os.path.join(OUT_DIR, split, sub)
            paths   = glob.glob(os.path.join(in_dir, '*'))
            logger.info(f"[{split}/{sub}] Processing {len(paths)} images, starting standardization")
            for p in tqdm(paths, desc=f"{split}/{sub}"):
                img = cv2.imread(p)
                if img is None:
                    logger.warning(f"Failed to read: {p}")
                    continue
                std = standardize_worm(img, L_template, W_template, W_max)
                if std is None:
                    logger.warning(f"Standardization failed: {p}")
                    continue
                cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), std)

    logger.info("All splits standardization completed.")

if __name__ == "__main__":
    main()
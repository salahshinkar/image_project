
# Values chosen on the DEVELOPMENT set only (see the comments for the reason)

CONFIG_A = {
    "channel": "red",           # "gray" or "red": polyps differ more from tissue in red
    "use_roi": True,            # ignore the black image border when thresholding
    "roi_dark_thresh": 20,      # pixels darker than this belong to the black border
    "roi_erode_size": 15,       # shrink the valid area to drop the border edge
    "exclude_highlights": False,  # remove specular reflections (needs hole filling)
    "highlight_thresh": 230,    # gray level of specular reflections
    "enhancement": "stretch",   # see enhance() for all options; CLAHE lowered IoU
    "threshold": "otsu",        # "otsu" or "global"
    "clip_limit": 2.0,          # CLAHE contrast limit
    "tile_grid_size": (8, 8),   # CLAHE tiles
}

CONFIG_B = {
    **CONFIG_A,
    "denoise": "median",        # none, mean, gaussian, median, alpha_trimmed, butterworth
    "kernel_size": 5,           # spatial filter size
    "cutoff_d0": 60.0,          # Butterworth cutoff
    "order": 2,                 # Butterworth order
    "segmentation": "otsu",     # otsu, adaptive, edge, global (adaptive/edge were lower)
    "block_size": 101,          # adaptive threshold window
    "c": -5,                    # negative: keep pixels brighter than local mean
    "detector": "sobel",        # used when segmentation = "edge"
}

CONFIG_C = {
    **CONFIG_B,
    "exclude_highlights": True,  # reflections become holes, filled by fill_holes
    "op_order": "close_then_open",
    "se_shape": "ellipse",
    "se_size": 9,
    "min_area": 500,            # remove objects smaller than this (pixels)
    "fill_holes": True,
    "keep_largest": True,       # keep only the largest object (one polyp per image)
}

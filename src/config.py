
CONFIG_A = {
    "enhancement": "clahe",     # see enhance() for all options
    "threshold": "otsu",        # "otsu" or "global"
    "clip_limit": 2.0,          # CLAHE contrast limit
    "tile_grid_size": (8, 8),   # CLAHE tiles
}

CONFIG_B = {
    **CONFIG_A,
    "denoise": "gaussian",        # none, mean, gaussian, median, alpha_trimmed, butterworth
    "kernel_size": 5,           # spatial filter size
    "cutoff_d0": 60.0,          # Butterworth cutoff
    "order": 2,                 # Butterworth order
    "segmentation": "adaptive", # adaptive, edge, otsu, global
    "block_size": 101,          # large window because polyps are large
    "c": -5,                    # negative: keep pixels brighter than local mean
    "detector": "sobel",        # used when segmentation = "edge"
}

CONFIG_C = {
    **CONFIG_B,
    "op_order": "open_then_close",
    "se_shape": "ellipse",
    "se_size": 5,
    "min_area": 500,            # remove objects smaller than this (pixels)
    "fill_holes": True,
}

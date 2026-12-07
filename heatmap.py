import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.ndimage import label

folder_path = "ImgsC"
valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

#Parameters
dark_threshold = 200 # Threshold for identifying dark pixels (0 = black, 255 = white)
min_wall_pixels = 3000 #Minimum number of pixels for a connected component to be considered a wall
buffer_radius = 1      #Number of pixels to expand the wall in all directions when Identifying walls

#suggested for ImgsC:
#Dark threshold: 200, min_wall_pixels: 3000, buffer_radius: 1

#suggested for ImgsA/B:
#Dark threshold: Avg, already calculating in code, min_wall_pixels: 1000, buffer_radius: 1

colors = [
    "#B3E5FC",  
    "#03A9F4",  
    "#FFF176",  
    "#FF9800",  
    "#D32F2F",  
    "#7F0000"
]
custom_cmap = LinearSegmentedColormap.from_list("CyanToDarkRed", colors, N=256)

image_files = [
    os.path.join(folder_path, f) for f in sorted(os.listdir(folder_path))
    if f.lower().endswith(valid_extensions)
]

if not image_files:
    raise FileNotFoundError(f"No image files found in {folder_path}")

print(f"Found {len(image_files)} images for processing.")

heatmap_accumulator = None
base_shape = None
structure_8_connected = np.ones((3, 3), dtype=int)

#Going over each image to identify walls and accumulate heatmap data
for idx, img_path in enumerate(image_files):
    img = Image.open(img_path).convert('L')
    img_array = np.array(img)

    if heatmap_accumulator is None:
        heatmap_accumulator = np.zeros_like(img_array, dtype=np.float64)
        base_shape = img_array.shape
    elif img_array.shape != base_shape:
        img_pil = Image.fromarray(img_array.astype(np.uint8))
        img_array = np.array(img_pil.resize((base_shape[1], base_shape[0]), Image.NEAREST))


    if folder_path == "ImgsC": #ImgsC: Narrow domains
        dark_pixels = img_array < dark_threshold
    else: #ImgsA/B: Thick Domain
        threshold = np.mean(img_array)
        binary_img = img_array > threshold
        walls = np.zeros_like(binary_img, dtype=bool)

        horiz_diff = binary_img[:, :-1] != binary_img[:, 1:]
        walls[:, :-1] |= horiz_diff
        walls[:, 1:]  |= horiz_diff

        vert_diff = binary_img[:-1, :] != binary_img[1:, :]
        walls[:-1, :] |= vert_diff
        walls[1:, :]  |= vert_diff

    #Removing noise
    if min_wall_pixels > 0:
        labeled_walls, _ = label(walls, structure=structure_8_connected)
        wall_sizes = np.bincount(labeled_walls.ravel())
        wall_sizes[0] = 0  # Ignore the background component (label 0) 
        walls = wall_sizes[labeled_walls] >= min_wall_pixels

    if buffer_radius > 0:
        horiz_buf = walls.copy()
        for d in range(1, buffer_radius + 1):
            horiz_buf[:, d:]  |= walls[:, :-d]
            horiz_buf[:, :-d] |= walls[:, d:]

        buffered_walls = horiz_buf.copy()
        for d in range(1, buffer_radius + 1):
            buffered_walls[d:, :]  |= horiz_buf[:-d, :]
            buffered_walls[:-d, :] |= horiz_buf[d:, :]

        walls = buffered_walls
    heatmap_accumulator += walls.astype(np.float64)    

mask_zeros = True
if mask_zeros:
    plot_data = np.ma.masked_where(heatmap_accumulator == 0, heatmap_accumulator)
    custom_cmap.set_bad(color='white')
    vmin_val = 1
else:
    plot_data = heatmap_accumulator
    vmin_val = 0

max_overlaps = max(1, int(np.max(heatmap_accumulator)))
print(f"Maximum overlaps at any point: {max_overlaps} from {len(image_files)} images.")

plt.figure(figsize=(10, 8), dpi=150)
im = plt.imshow(plot_data, cmap=custom_cmap, vmin=vmin_val, vmax=max_overlaps)
cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
cbar.set_label('times the border crossed the spot (with buffer)', fontsize=12)
plt.title(f'Heat Map ({len(image_files)} images, buffer={buffer_radius}px)', fontsize=14)
plt.axis('off')
plt.tight_layout()

plt.savefig("domain_walls_heatmap_clean.png", dpi=300, bbox_inches='tight')
plt.show()
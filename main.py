from PIL import Image, ImageDraw
import numpy as np
from sklearn.cluster import KMeans
import cv2

# --- SETTINGS ---
NUM_COLORS = 10
GRID_SIZE = (60, 40)  
BLOCK_SIZE = 20       
IMAGE_PATH = "img/test-snoopy.jpeg"

# --- LOAD IMAGE ---
img = Image.open(IMAGE_PATH).convert("RGB")

# --- DOWNSCALE to grid resolution ---
img_grid = img.resize(GRID_SIZE, Image.LANCZOS)

# --- LIGHT SMOOTHING before KMeans ---
# just enough to help KMeans find clean color regions
# keeping this gentle (3,3) so it doesn't wipe out minority colors like the pink
img_array = np.array(img_grid)
img_smoothed = cv2.GaussianBlur(img_array, (3, 3), 0)

# --- RUN KMEANS ---
pixels = img_smoothed.reshape(-1, 3)
kmeans = KMeans(n_clusters=NUM_COLORS, random_state=42, n_init=10)
kmeans.fit(pixels)
dominant_colors = kmeans.cluster_centers_.astype(int)

# --- SHOW PALETTE and let user pick ---
print("\nHere are the colors found in your image:\n")
for i, color in enumerate(dominant_colors):
    print(f"  [{i+1}] RGB{tuple(color)}")

palette_width = 100
palette_height = 100
palette_img = Image.new("RGB", (NUM_COLORS * palette_width, palette_height))
draw = ImageDraw.Draw(palette_img)

for i, color in enumerate(dominant_colors):
    x_start = i * palette_width
    draw.rectangle([x_start, 0, x_start + palette_width, palette_height], fill=tuple(color))
    brightness = sum(color) / 3
    text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)
    draw.text((x_start + 40, 40), str(i + 1), fill=text_color)

palette_img.save("palette_output.png")
palette_img.show()

# --- GET USER SELECTION ---
print("\nWhich colors do you want to keep?")
print("Enter numbers separated by commas (e.g. 1,3,4): ")
user_input = input()
selected_indices = [int(x.strip()) - 1 for x in user_input.split(",")]
selected_colors = dominant_colors[selected_indices]
print(f"\nGreat! Using {len(selected_colors)} colors for your pattern.")

# --- REMAP grid pixels to selected colors ---
def find_closest_color(pixel, colors):
    distances = [np.linalg.norm(pixel - color) for color in colors]
    return np.argmin(distances)

print("Remapping image to selected colors...")
grid_pixels = img_smoothed.reshape(-1, 3)
labels = np.array([find_closest_color(p, selected_colors) for p in grid_pixels])
recolored_pixels = selected_colors[labels]
recolored_grid = recolored_pixels.reshape((*GRID_SIZE[::-1], 3)).astype(np.uint8)

# --- CLEANUP PASS (now happens AFTER color selection) ---
# removes isolated stray pixels that don't match any of their neighbors
def remove_stray_pixels(grid):
    cleaned = grid.copy()
    rows, cols, _ = grid.shape
    
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            neighbors = [
                tuple(grid[y-1, x]),  # up
                tuple(grid[y+1, x]),  # down
                tuple(grid[y, x-1]),  # left
                tuple(grid[y, x+1])   # right
            ]
            current = tuple(grid[y, x])
            
            # if this pixel matches none of its neighbors it's a stray
            if current not in neighbors:
                most_common = max(set(neighbors), key=neighbors.count)
                cleaned[y, x] = most_common
    
    return cleaned

print("Cleaning up stray pixels...")
recolored_grid = remove_stray_pixels(recolored_grid)

# --- SCALE BACK UP blocky style ---
output_size = (GRID_SIZE[0] * BLOCK_SIZE, GRID_SIZE[1] * BLOCK_SIZE)
grid_img = Image.fromarray(recolored_grid)
output_img = grid_img.resize(output_size, Image.NEAREST)

output_img.save("quantized_output.png")
output_img.show()

print(f"\nDone! Your pattern grid is {GRID_SIZE[0]} stitches wide x {GRID_SIZE[1]} rows tall.")
print("Check quantized_output.png to see your crochet pattern.")
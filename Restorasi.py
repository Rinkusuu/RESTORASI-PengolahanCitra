import cv2
import numpy as np
import os

MAX_SIZE = 512

def resize_keep_aspect(img):
    h, w = img.shape[:2]
    if w > h:
        new_w = MAX_SIZE
        new_h = int(h * (MAX_SIZE / w))
    else:
        new_h = MAX_SIZE
        new_w = int(w * (MAX_SIZE / h))
    return cv2.resize(img, (new_w, new_h))

# INPUT FILES
rgb_files = [
    ("landscape_rgb", "input/landscape_rgb.png"),
    ("portrait_rgb", "input/portrait_rgb.png"),
]

rgb_images = []
for name, file in rgb_files:
    img = cv2.imread(file)
    if img is None:
        raise ValueError(f"File not found: {file}")
    img = resize_keep_aspect(img)
    rgb_images.append((name, img))


# ALL INPUTS (RGB + GRAY)
input_images = []

# landscape
land_name, land_rgb = rgb_images[0]
land_gray = cv2.cvtColor(land_rgb, cv2.COLOR_BGR2GRAY)
land_gray = cv2.cvtColor(land_gray, cv2.COLOR_GRAY2BGR)

input_images.append(("landscape_rgb", land_rgb))
input_images.append(("landscape_gray", land_gray))

# portrait
port_name, port_rgb = rgb_images[1]
port_gray = cv2.cvtColor(port_rgb, cv2.COLOR_BGR2GRAY)
port_gray = cv2.cvtColor(port_gray, cv2.COLOR_GRAY2BGR)

input_images.append(("portrait_rgb", port_rgb))
input_images.append(("portrait_gray", port_gray))


# GENERATE FOLDERS PER INPUT
for name, _ in input_images:
    os.makedirs(f"output/{name}/input", exist_ok=True)
    os.makedirs(f"output/{name}/noise", exist_ok=True)
    os.makedirs(f"output/{name}/filtered", exist_ok=True)


# SAVE INPUT IMAGES
for name, img in input_images:
    cv2.imwrite(f"output/{name}/input/{name}.png", img)


# NOISE FUNCTIONS
def salt_pepper(img, amount):
    noisy = img.copy()
    num = int(amount * img.size)
    h, w = img.shape[:2]

    ys = np.random.randint(0, h, num)
    xs = np.random.randint(0, w, num)
    values = np.random.randint(0, 2, num) * 255

    noisy[ys, xs] = values[:, None]
    return noisy


def gaussian_noise(img, sigma):
    noise = np.random.normal(0, sigma, img.shape)
    noisy = img + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# MANUAL FILTERS
def apply_filter(img, mode):
    pad = 1
    h, w = img.shape[:2]
    out = np.zeros_like(img)

    padded = np.pad(img, ((pad,pad),(pad,pad),(0,0)), mode="edge")

    for y in range(h):
        for x in range(w):
            window = padded[y:y+3, x:x+3]
            if mode == "mean":
                out[y,x] = np.mean(window, axis=(0,1))
            elif mode == "median":
                out[y,x] = np.median(window, axis=(0,1))
            elif mode == "min":
                out[y,x] = np.min(window, axis=(0,1))
            elif mode == "max":
                out[y,x] = np.max(window, axis=(0,1))
    return out


def mse(a, b):
    return np.mean((a.astype(np.float32) - b.astype(np.float32))**2)


# PROCESS
noise_levels = {
    "sp-low": ("salt_pepper", 0.005),
    "sp-high": ("salt_pepper", 0.05),
    "gauss-low": ("gaussian", 10),
    "gauss-high": ("gaussian", 25),
}

filters = ["min", "max", "median", "mean"]


for input_name, original in input_images:

    for noise_name, (method, level) in noise_levels.items():

        # --- generate noise ---
        if method == "salt_pepper":
            noisy = salt_pepper(original, level)
        else:
            noisy = gaussian_noise(original, level)

        # save noise
        noise_path = f"output/{input_name}/noise/{noise_name}.png"
        cv2.imwrite(noise_path, noisy)

        # --- filtering ---
        for filt in filters:
            filtered = apply_filter(noisy, filt)
            filt_path = f"output/{input_name}/filtered/{noise_name}_{filt}.png"
            cv2.imwrite(filt_path, filtered)

            # print MSE log
            print(f"MSE: {input_name} | {noise_name} | {filt} = {mse(original, filtered):.2f}")

print("\nSUKSES! Folder output sudah dipisah per input & file diberi nama deskriptif.")

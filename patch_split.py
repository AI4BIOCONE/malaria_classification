import os
from PIL import Image
import numpy as np
from IPython.display import clear_output
import os
from PIL import Image
from skimage.exposure import match_histograms


data_dir = 'db-malaria'
data_dir_patches = 'db-malaria-patches'
reference_dir = 'kaggle-db-malaria'
classes = []
for cls in os.listdir(data_dir):
    classes.append(cls)


def extract_3x3_patches(image_path):
    """
    Image split into 3x3 patches.

    Args:
        image_path (str): Image path.

    Returns:
        List[np.ndarray]: list of 9 patches.
    """
    img = Image.open(image_path)
    img_np = np.array(img)
    h, w = img_np.shape[:2]

    # Calcolo dimensioni di ogni patch
    patch_h = h // 3
    patch_w = w // 3

    patches = []
    for i in range(3):  # righe
        for j in range(3):  # colonne
            patch = img_np[i*patch_h:(i+1)*patch_h, j*patch_w:(j+1)*patch_w]
            patches.append(patch)

    return patches


if __name__ == "__main__":
    for c in classes:

        print(f"Processing class: {c}")
        patches_dir = data_dir_patches
        images_dir = os.path.join(data_dir, c)
        reference_dir = os.path.join('kaggle-db-malaria', c)

        reference_img = Image.open(reference_dir + '/' + os.listdir(reference_dir)[0])
        reference_np = np.array(reference_img)

        # Create directory for patches if it doesn't exist
        if not os.path.exists(patches_dir):
            os.makedirs(patches_dir)

        # Only images with specific extensions
        images = [img for img in os.listdir(images_dir) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

        for i, img in enumerate(images):
            print(f"Processing image {i + 1}/{len(images)} in class {c}")
            img_path = os.path.join(images_dir, img)

            # Usa la nuova funzione per ottenere 9 patch
            patches = extract_3x3_patches(img_path)

            # Save each patch with a unique name
            for j, patch in enumerate(patches):
                # Histogram matching
                patch = match_histograms(patch, reference_np, channel_axis=-1)

                patch_img = Image.fromarray(patch)
                patch_filename = f"{c}_{i}_{j}.png"
                patch_img.save(os.path.join(patches_dir, c, patch_filename))

        clear_output(wait=True)
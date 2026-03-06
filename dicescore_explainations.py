import torch 
import os
from torch.utils.data import DataLoader
from datasets import load_dataset
from k_fold_models import resnet_model, vit_model, resnet_vit_model
from sklearn.model_selection import StratifiedGroupKFold
from k_fold_retraining import *
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, GradCAMElementWise
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from explain import merged_cam_contribution, reshape_transform, make_preprocess_val
import random
import numpy as np
import cv2
from skimage import measure, morphology


def dice_score(y_true, y_pred, smooth=1e-6):
    intersection = torch.sum(y_true*y_pred)
    sum_true_pred = torch.sum(y_true) + torch.sum(y_pred) 
    return (2 * intersection + smooth) / (sum_true_pred + smooth)

def create_mask_from_explainations(explainations, th=0.7, min_size=10):
    masks = torch.zeros_like(explainations)
    for i, explaination in enumerate(explainations):
        mx = torch.quantile(explaination.flatten(), th)
        idxs = explaination>mx
        masks[i, idxs] = 1.0
    
    masks_new = []
    for mask in masks: 
        mask = remove_small_islands(mask.cpu().detach().numpy(), min_size=min_size)
        masks_new.append(torch.tensor(mask))
    masks_new = torch.stack(masks_new)
    return masks_new 

def get_segmentation(subject_id, class_name):

    segmentation_path = cwd + os.sep + "kaggle-db-segmentations"
    found = False
    path = segmentation_path + os.sep + class_name
    for filename in os.listdir(path):
        curr_subid = filename.split("-")[0] + "-" + filename.split("-")[1]
        if curr_subid == subject_id:
            #print(subject_id, path + os.sep + filename)
            found = True   
            break
    if found:
        seg_image_path = path + os.sep + filename
        seg = Image.open(seg_image_path).convert("L")     
        return seg
    
def get_segmentations(subject_ids, image_processor, labels):

    segmentations = []
    for i, subject_id in enumerate(subject_ids):
        #print(subject_id)
        if "-" not in subject_id:
            subject_id = subject_id[:-4] + "-" + subject_id[-4:] 

        label = labels[i]
        #print(subject_id)
        seg = get_segmentation(subject_id, label)
        seg = image_processor({"image": [seg.copy()]}, segmentation=True)["pixel_values"][0]
        #print(f"Target segmentation original shape: {seg.shape}")
        if torch.equal(seg, torch.zeros_like(seg)):
            print(f"All zero segmentation for subject {subject_id}")
        segmentations.append(seg)
    segmentations = np.stack(segmentations)
    segmentations = torch.from_numpy(segmentations)
    return segmentations

def collate_fn_explain(batch):
    #print(batch[0]['subject_id'])
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch])
    ids = [b["subject_id"] for b in batch]
    return {"pixel_values": pixel_values, "labels": labels, "subject_ids": ids}

def get_explaination(model, input, class_id):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model_name = model.__class__.__name__
    model.eval()
    
    wrapped_model = LogitsModelWrapper(model)

    # Select target layer based on model type
    if model_name == "ResNetForImageClassification":
        target_layer = model.resnet.encoder.stages[-1].layers[-1].layer[-1].convolution
        target_layers = [target_layer]
    elif model_name == "ViTForImageClassification":
        target_layer = model.vit.encoder.layer[-1].layernorm_before
        target_layers = [target_layer]
    else:  # ResNetViT model
        target_layer_resnet = model.resnet.encoder.stages[-1].layers[-1].layer[-1].convolution
        target_layer_vit = model.vit.encoder.layer[-1].layernorm_before
        target_layers = [target_layer_resnet, target_layer_vit]

    # Attach hooks for debugging shapes
    #for layer in target_layers:
    #    layer.register_forward_hook(print_activation_shape)
    #    layer.register_backward_hook(print_gradient_shape)
            
    cam_methods = {
        'GradCAMElementWise': GradCAMElementWise,
    }

    for j, (name, cam_class) in enumerate(cam_methods.items()):
        #print(f"Applying {name}...")
        if model_name == "ResNetViTForImageClassification":

            targets = [ClassifierOutputTarget(class_id), ClassifierOutputTarget(class_id)]

            # For ResNet (no reshape)
            print("Computing ResNet contribution...")
            cam_resnet = cam_class(model=wrapped_model, target_layers=[target_layer_resnet])
            mask_resnet = cam_resnet(input, targets=[targets[0]], eigen_smooth=True, aug_smooth=True)[0]

            # For ViT with reshape
            print("Computing ViT contribution...")
            cam_vit = cam_class(
                model=wrapped_model,
                target_layers=[target_layer_vit],
                reshape_transform=reshape_transform
            )
            mask_vit = cam_vit(input, targets=[targets[1]], eigen_smooth=True, aug_smooth=True)[0]
            # Merge contributions
            mask = merged_cam_contribution(mask_resnet, mask_vit) #merged mask
            
            del cam_resnet
            del cam_vit
            del mask_resnet
            del mask_vit

        elif model_name == "ViTForImageClassification":
            # For ViT with reshape
            targets = [ClassifierOutputTarget(class_id)]
            cam_vit = cam_class(
                        model=wrapped_model,
                        target_layers=target_layers,
                        reshape_transform=reshape_transform
            )
            mask = cam_vit(input, targets=targets, eigen_smooth=True, aug_smooth=True)[0]

        else:
            with cam_class(model=wrapped_model, target_layers=target_layers) as cam:
                targets = [ClassifierOutputTarget(class_id)]
                mask = cam(input, targets=targets, eigen_smooth=True, aug_smooth=True)[0]

        mask = torch.from_numpy(mask)           
        return mask
    
def get_explainations(model, inputs, labels):

    explainations = []
    for i, (input, label) in enumerate(zip(inputs, labels)):
        print(f"{i+1}\{len(inputs)}", end="\r")
        input = input.unsqueeze(0)
        explaination = get_explaination(model, input, label)
        explainations.append(explaination)
    explainations = torch.stack(explainations)
    return explainations


def get_centroids_mask(binary_mask, radius=3):
    """
    Create a binary mask showing only the centroids of objects in the input binary mask.
    
    Args:
        binary_mask: numpy array, binary image (0s and 1s or 0s and 255)
        radius: int, radius of centroid markers (default 3 pixels)
    
    Returns:
        numpy array: binary mask with only centroid positions marked
    """
    if binary_mask.dtype == np.float32 or binary_mask.dtype == np.float64:
        # Convert 0-1 float to 0-255 uint8
        binary_mask = (binary_mask * 255).astype(np.uint8)
    elif binary_mask.max() <= 1.0:
        # Handle 0-1 range even if not float dtype
        binary_mask = (binary_mask * 255).astype(np.uint8)
    else:
        # Already 0-255 uint8
        binary_mask = binary_mask.astype(np.uint8)
    _, thresh = cv2.threshold(binary_mask.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #print(contours)
    # Create output mask (same size as input)
    centroids_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    
    for contour in contours:
        # Skip very small contours (noise)
        if len(contour) < 10:
            continue
            
        # Calculate moments to get centroid
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Draw small circle at centroid position
            cv2.circle(centroids_mask, (cx, cy), radius, 255, -1)
    
    return centroids_mask

def get_centroids_masks(binary_masks, radius=3):
    centroids_masks = []
    for binary_mask in binary_masks:
        binary_mask = binary_mask.cpu().detach().numpy()
        centroids_mask = get_centroids_mask(binary_mask, radius=radius)
        centroids_masks.append(torch.from_numpy(centroids_mask))
    centroids_masks = torch.stack(centroids_masks)
    return centroids_masks


import matplotlib.pyplot as plt
import torch
import numpy as np

def visualize_explanation(image, explaination, mask_explaination, segmentation, score, subject_id, label):

    # Get numpy arrays
    mask_from_explaination = mask_explaination.detach().cpu().numpy()
    mask_gt = segmentation.detach().cpu().numpy()
    explaination = explaination.detach().cpu().numpy()
    image = image.permute(1, 2, 0).detach().cpu().numpy()

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(image, vmin=image.min(), vmax=image.max())
    axes[0].set_title(f"Image - {subject_id} \n Class {label}")
    axes[0].axis("off")

    axes[2].imshow(mask_from_explaination, cmap="binary_r")
    axes[2].set_title("Explanation Mask")
    axes[2].axis("off")

    axes[3].imshow(mask_gt, cmap="binary_r")
    masked_img = image * mask_gt[:, :, np.newaxis]
    axes[3].imshow(masked_img)
    # Add contours on top (white lines, thickness 1)
    contours, _ = cv2.findContours(mask_gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour_list = [c.reshape(-1, 2) for c in contours]
        # Use plot() for irregular contours
        for contour in contour_list:
            axes[3].plot(contour[:, 0], contour[:, 1], color='white', linewidth=1)  # 
    axes[3].set_title("Ground Truth Centroids Mask")
    axes[3].axis("off")

    # Overlay visualization
    axes[1].imshow(image)
    im = axes[1].imshow(explaination, cmap="jet", alpha=0.5)
    fig.colorbar(im, ax=axes[1], orientation='horizontal')
    axes[1].set_title(f"Overlay (Dice: {score:.4f})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()
    return fig 

def remove_small_islands(mask, min_size=10):
    # Convert PIL Image to numpy array if needed
    if hasattr(mask, 'dtype') == False:  # It's a PIL Image
        mask = np.array(mask)
    
    # Ensure it's binary (0s and 1s)
    mask = (mask > 0).astype(np.uint8)
    
    # Find connected components (islands)
    labels = measure.label(mask, background=0)
    
    # Calculate size of each island
    island_sizes = np.bincount(labels.ravel())[1:]  # Skip background (label 0)
    
    # Keep only islands larger than min_size
    large_islands = island_sizes > min_size
    keep_labels = np.zeros(len(island_sizes), dtype=bool)
    keep_labels[large_islands] = True
    
    # Create new mask keeping only large islands
    new_mask = np.isin(labels.ravel(), np.arange(1, len(island_sizes)+1)[keep_labels]).reshape(labels.shape)

    return new_mask.astype(mask.dtype)


def main():

    cwd = os.getcwd()
    data_dir = os.path.join(cwd, "kaggle-db-malaria")
    dataset = load_dataset("imagefolder", data_dir=data_dir, drop_labels=False)['train']
    dataset = dataset.map(add_subjectid, batched=True, batch_size=32)

    label2id, id2label, num_labels = label_setting(dataset)
    
    k_folds = 5
    skf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=42)

    preprocess_train = make_preprocess_train()
    preprocess_val = make_preprocess_val()

    # array con le label del dataset
    labels = np.array(dataset["label"])
    groups = np.array(dataset["subject_id"])

    print("Number of unknown subject-ids: ", np.sum(groups == None))

    models_dict = {}
    models = ["resnet-vit"]#["resnet", "vit", "resnet-vit"]
    dice_values = {}

    for chosen_model in models:
        dice_values[chosen_model] = []
        print(chosen_model)

        idxs = np.zeros(len(labels))
        for fold, (train_idx, val_idx) in enumerate(skf.split(idxs, labels, groups)):

            print(f"===== Fold {fold+1}/{k_folds} =====")

            train_ds = dataset.select(train_idx)
            val_ds = dataset.select(val_idx)
            train_ds.set_transform(preprocess_train)
            val_ds.set_transform(preprocess_val)
           
            if "resnet-vit" in chosen_model:
                model = resnet_vit_model(
                    num_labels=num_labels,
                    label2id=label2id,
                    id2label=id2label
                )
            elif "resnet" in chosen_model:
                model = resnet_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=False)
            elif "vit" in chosen_model:
                model = vit_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=False)
            else:
                raise ValueError(f"Unknown model: {chosen_model}")

            model_name = f"{chosen_model.split('/')[-1]}-fold{fold+1}"

            model_path = f"results/{model_name}"
            if os.path.exists(model_path) and "checkpoint" in os.listdir(model_path)[0]:
                checkpoint_path = cwd + os.sep + model_path + os.sep + os.listdir(model_path)[0]
            else:
                raise Exception(f"Checkpoint not found for {model_name}")

            print("Loading checkpoint: ", checkpoint_path)
            model = model.from_pretrained(checkpoint_path) 
            models_dict[model_name] = model

            break

        val_loader = DataLoader(val_ds, batch_size=8, collate_fn=collate_fn_explain)
        image_processor = make_preprocess_val()

        scores = []
        for i, batch in enumerate(val_loader):
            print(f"{i+1}\{len(val_loader)}", end = "\r")
            images = batch["pixel_values"]
            subject_ids = batch["subject_ids"]
            labels_ = batch["labels"]
            class_names = [id2label[label.item()] for label in labels_]
            segmentations = get_segmentations(subject_ids, image_processor, class_names)
            explainations = get_explainations(model, images, labels_)
            mask_explainations = create_mask_from_explainations(explainations, th = 0.99, min_size=10)
            #mask_explainations_centroids = get_centroids_masks(mask_explainations, radius=5)            
            score = dice_score(mask_explainations, segmentations)
            scores.append(score)
            #break

        dice_values[chosen_model] = np.mean(scores)
        
        idx = 0 #random.choice(range(len(batch)-1))
        image = batch["pixel_values"][idx]
        label = id2label[(batch["labels"][idx]).item()]
        subject_id = batch["subject_ids"][idx]
        explaination_to_show = explainations[idx]
        mask_explaination = mask_explainations[idx]
        mask_gt = segmentations[idx].squeeze()
        score = dice_score(mask_explaination, mask_gt)
        fig = visualize_explanation(image, explaination_to_show, mask_explaination, mask_gt, score, subject_id, label)
        fig.savefig(f"imgs/{model_name}_gradcam.png", dpi=600)

    print(dice_values)

if __name__ == "__main__":

    main()
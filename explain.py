import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch import nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, XGradCAM, LayerCAM, GradCAMElementWise
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from transformers.models.vit.modeling_vit import ViTLayer
from torchvision.transforms import Compose, CenterCrop, ToTensor, Resize, Normalize
import gc 
from torch.cuda import empty_cache

output_dir = "explainability_results"
os.makedirs(output_dir, exist_ok=True)


import numpy as np
from pytorch_grad_cam.utils.image import show_cam_on_image

def make_preprocess_val():
    def preprocess(example_batch, segmentation=False):
        normalize = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        val_transforms = Compose([
            CenterCrop(1636), #1636
            Resize((1024, 1024)),
            ToTensor(),
            normalize,
        ])
        seg_transforms = Compose([
            CenterCrop(1636),
            Resize((1024, 1024)),
            ToTensor(),
        ])

        # Assume these are raw PIL Images
        if not segmentation:
            example_batch["pixel_values"] = [
                val_transforms(image.convert("RGB")) for image in example_batch["image"]
            ]
        else:
            example_batch["pixel_values"] = [
                seg_transforms(image) for image in example_batch["image"]
            ]
        return example_batch
    return preprocess

def plot_separate_cam_contributions(original_image, mask_resnet, mask_vit, class_name, target_segmentation, mask, method_name="GradCAM"):
    """
    Plot separate GradCAM heatmaps for ResNet and ViT contributions side by side.

    Args:
      original_image: numpy array of shape [H, W, 3], scaled between 0 and 1.
      mask_resnet: numpy array of ResNet GradCAM mask, shape [H, W].
      mask_vit: numpy array of ViT GradCAM mask, shape [H, W].
      class_name: string, class label for title.
    """

    fig, axs = plt.subplots(1, 5, figsize=(18, 6))

    axs[0].imshow(original_image)
    axs[0].set_title(f"Original Image\nClass: P. {class_name.lower()}", fontsize = 14, weight="bold")
    axs[0].axis('off')

    heatmap_resnet = show_cam_on_image(original_image, mask_resnet, use_rgb=True)
    heatmap_vit = show_cam_on_image(original_image, mask_vit, use_rgb=True)

    im = axs[1].imshow(heatmap_resnet)
    axs[1].set_title(f"ResNet\n{method_name}", fontsize = 14, weight="bold")
    axs[1].axis('off')
    fig.colorbar(im, ax=axs[1], orientation='horizontal')
   
    im = axs[2].imshow(heatmap_vit)
    axs[2].set_title(f"ViT\n{method_name}", fontsize = 14, weight="bold")
    axs[2].axis('off')
    fig.colorbar(im, ax=axs[2], orientation='horizontal')
    
    im = axs[3].imshow(show_cam_on_image(original_image, mask, use_rgb=True))
    axs[3].set_title(f"ResNet+ViT\n{method_name}", fontsize = 14, weight="bold")
    axs[3].axis('off')
    fig.colorbar(im, ax=axs[3], orientation='horizontal')

    axs[4].imshow(target_segmentation, cmap='gray')
    axs[4].set_title("Target Segmentation", fontsize = 14, weight="bold")
    axs[4].axis('off')

    #plt.tight_layout()
    save_path = os.path.join(output_dir, f"{class_name}_{method_name}_separate_CAMs.png")
    fig.savefig(save_path, dpi=600)
    #plt.show()

def merged_cam_contribution(mask_resnet, mask_vit):
    """
    Merged GradCAM heatmap combining ResNet and ViT contributions.

    Args:
      mask_resnet: numpy array of ResNet GradCAM mask, shape [H, W].
      mask_vit: numpy array of ViT GradCAM mask, shape [H, W].
    Returns:
      combined_mask: numpy array of combined GradCAM mask, shape [H, W]
    """
    """
    Remove shared contributions between ResNet and ViT masks.
    Returns unique contributions: resnet_only + vit_only (excludes intersection).
    """
    """
    # Convert to numpy arrays if PIL Images
    if isinstance(mask_resnet, Image.Image):
        mask_resnet = np.array(mask_resnet)
    if isinstance(mask_vit, Image.Image):
        mask_vit = np.array(mask_vit)
    
    # Binarize masks (>0 becomes 1)
    mask_resnet = (mask_resnet > 0).astype(np.uint8)
    mask_vit = (mask_vit > 0).astype(np.uint8)
    
    # Remove shared contributions (intersection)
    # resnet_only = mask_resnet AND NOT mask_vit
    # vit_only = mask_vit AND NOT mask_resnet  
    resnet_only = mask_resnet * (1 - mask_vit)
    vit_only = mask_vit * (1 - mask_resnet)
    
    # Merge unique contributions
    combined_mask = ((resnet_only + vit_only) / 2).astype(np.float32)
    """
    combined_mask = (mask_resnet + mask_vit) / 2.0 
    return combined_mask


class ResVitReshapeTransform:
    def __init__(self, target_layer):
        self.target_layer = target_layer

    def __call__(self, tensor):
        if isinstance(self.target_layer, ViTLayer):
            tensor = tensor[:, 1:, :]  # Remove CLS token
            height = width = int((tensor.size(1)) ** 0.5)
            result = tensor.permute(0, 2, 1).contiguous()
            result = result.view(result.size(0), result.size(1), height, width)
            return result
        else:
            return tensor

def reshape_transform(tensor, height=64, width=64):
    result = tensor[:, 1 :  , :].reshape(tensor.size(0),
        height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result


def label_setting(dataset):
    labels = dataset.features["label"].names
    label2id, id2label = dict(), dict()
    for i, label in enumerate(labels):
        label2id[label] = i
        id2label[i] = label
    return label2id, id2label, len(labels)

class LogitsModelWrapper(nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model
    def forward(self, *args, **kwargs):
        return self.hf_model(*args, **kwargs).logits

def get_example_by_class(dataset, target_class_id, id2label, random = False):
    
    import random as rnd
    cwd = os.getcwd()
    sep = os.sep
    dataset.set_format(type='python')
    segmentation_path = cwd + sep + "kaggle-db-segmentations" + sep + id2label[target_class_id] + sep
    if random:
        
        filtered_examples = [example for example in dataset if example["label"] == target_class_id]
        example = rnd.choice(filtered_examples)

        example_img = example["image"]
        example_img_name = example["filepath"].split(sep)[-1].split(".")[0]
        print(f"Selected example image: {example_img_name} for class {id2label[target_class_id]}")
        for file in os.listdir(segmentation_path):
            if file.split(".")[0] == example_img_name:
                print(f"Found corresponding segmentation file: {file}")
                seg_image_path = os.path.join(segmentation_path, file)
                segmentation = Image.open(seg_image_path).convert("L")
        return example, segmentation
    else:
        for example in dataset:
            if example["label"] == target_class_id:
                example_img_name = example["filepath"].split(os.sep)[-1].split(".")[0]
                for file in os.listdir(segmentation_path):
                    if file.split(".")[0] == example_img_name:
                        print(f"Found example image: {example_img_name} for class {id2label[target_class_id]}")
                        seg_image_path = os.path.join(segmentation_path, file)
                        example_seg = Image.open(seg_image_path).convert("L")
                example_img = example["image"]
                return example_img, example_seg
            else:
                get_example_by_class(dataset, target_class_id, id2label, random = random)
                #raise ValueError(f"No example found for class ID {target_class_id}")
    return None, None

def get_models_explainations(models, val_ds, id2label, output_dir):

    cam_methods = {
        'GradCAM': GradCAM,
        'GradCAM++': GradCAMPlusPlus,
        'XGradCAM': XGradCAM,
        'GradCAM\nElementWise': GradCAMElementWise,
        #'ScoreCAM': ScoreCAM,
        'LayerCAM': LayerCAM
    }

    def print_activation_shape(module, input, output):
        print(f"{module} forward output shape: {output.shape}")

    def print_gradient_shape(module, grad_input, grad_output):
        if grad_output[0] is not None:
            print(f"{module} backward grad_output shape: {grad_output[0].shape}")
        else:
            print(f"{module} backward grad_output is None")

    image_processor = make_preprocess_val()

    #print(image_processor)

    for class_id, class_name in id2label.items():
        print(f"Preparing explanations for class: {class_name} ({class_id})")
        class_id = int(class_id)
        image, target_segmentation = get_example_by_class(val_ds, class_id, id2label=id2label,random=True)
        image = image["image"] 
        
        #Preprocess image
        print("Preprocessing image...")
        input_tensor = image_processor({"image": [image.copy()]})["pixel_values"][0].unsqueeze(0)
        print(f"Input tensor shape after processing: {input_tensor.shape}")
        original_image = input_tensor.cpu().squeeze().permute(1, 2, 0).detach().numpy()
        print(f"Original image array shape: {original_image.shape}")

        print("Processing segmentation mask...")
        target_segmentation_preprocessed = image_processor({"image": [target_segmentation.copy()]}, segmentation=True)["pixel_values"][0]
        print(f"Target segmentation original shape: {target_segmentation_preprocessed.shape}")
        target_segmentation_np = target_segmentation_preprocessed[0].cpu().detach().numpy()
        print(f"Target segmentation array shape after processing: {target_segmentation_np.shape}")
        print(f"Target segmentation shape: {target_segmentation_np.shape}")

        fig, axs = plt.subplots(len(models), len(cam_methods)+2, figsize=(16, 8)) #2 for the original image + target segmentation

        if isinstance(axs, plt.Axes):
            axs = np.array([[axs]])
        elif axs.ndim == 1:
            axs = axs.reshape(len(models), len(cam_methods)+2)
        fig.suptitle(f"XAI Methods for Class: P. {class_name.lower()}", fontsize=18, weight="bold")

        map_modelname = {
            "ResNetForImageClassification": "ResNet50",
            "ViTForImageClassification": "ViT",
            "ResNetViTForImageClassification": "ResNet-ViT"
        }

        for i, (model_name, model) in enumerate(models.items()):
 
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            model_name = model.__class__.__name__
            print(f"\nProcessing model: {model_name}")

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
            
            if model_name == "ResNetViTForImageClassification":
                    
                    print("Plotting separate ResNet and ViT contributions...")
                    model.to("cpu")
                    wrapped_model.to("cpu")
                    input_tensor = input_tensor.to("cpu")
                    gc.collect()
                    empty_cache()

            for j, (name, cam_class) in enumerate(cam_methods.items()):
                print(f"Applying {name}...")
                import torchvision.transforms as T

                j += 1  # offset by 1 due to original image column

                if model_name == "ResNetViTForImageClassification":

                    targets = [ClassifierOutputTarget(class_id), ClassifierOutputTarget(class_id)]

                    # For ResNet (no reshape)
                    print("Computing ResNet contribution...")
                    cam_resnet = cam_class(model=wrapped_model, target_layers=[target_layer_resnet])
                    mask_resnet = cam_resnet(input_tensor, targets=[targets[0]], eigen_smooth=True, aug_smooth=True)[0]
                    if torch.is_tensor(mask_resnet):
                        mask_resnet = mask_resnet.cpu().detach().numpy()

                    # For ViT with reshape
                    print("Computing ViT contribution...")
                    cam_vit = cam_class(
                        model=wrapped_model,
                        target_layers=[target_layer_vit],
                        reshape_transform=reshape_transform
                    )
                    mask_vit = cam_vit(input_tensor, targets=[targets[1]], eigen_smooth=True, aug_smooth=True)[0]
                    if torch.is_tensor(mask_vit):
                        mask_vit = mask_vit.cpu().detach().numpy()

                    # Merge contributions
                    mask = merged_cam_contribution(mask_resnet, mask_vit) #merged mask
                    
                    plot_separate_cam_contributions(original_image, mask_resnet, mask_vit, class_name, target_segmentation_np, mask, method_name=name)
                    print("Plotted separate and merged CAM contributions.")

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
                    mask = cam_vit(input_tensor, targets=targets, eigen_smooth=True, aug_smooth=True)[0]
                    if torch.is_tensor(mask):
                        mask = mask.cpu().detach().numpy()

                else:
                    with cam_class(model=wrapped_model, target_layers=target_layers) as cam:
                        targets = [ClassifierOutputTarget(class_id)]
                        mask = cam(input_tensor, targets=targets, eigen_smooth=True, aug_smooth=True)[0]
                        if torch.is_tensor(mask):
                            mask = mask.cpu().detach().numpy()

                axs[i][j].imshow(original_image, alpha=1.0)
                axs[i][j].imshow(mask, cmap="jet", alpha=0.3)
                axs[i][j].axis("off")
                axs[i][j].set_title(name, fontsize = 12, weight = "bold")

            axs[i][0].axis("off")
            axs[i][0].imshow(original_image)
            axs[i][0].set_title("Original Image",  fontsize = 14, weight = "bold")
            axs[i][j+1].imshow(target_segmentation_np, cmap="gray")
            axs[i][j+1].axis("off")
            axs[i][j+1].set_title("Target Segmentation",  fontsize = 14, weight = "bold")

            model.to("cpu")
            del model
            del wrapped_model
            torch.cuda.empty_cache()

        #add text on the left side of the subplots
        y_pos = 0.70 - i * (1 / len(models)+1)
        fig.text(0.1, y_pos, map_modelname[model_name],
                va='center', ha='right', fontsize=18, rotation='horizontal')

        del input_tensor
        del original_image
        del target_segmentation_np
        del image
        del target_segmentation
        del target_segmentation_preprocessed
        plt.tight_layout()

        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f"{class_name}_CAMs.png")
        #plt.subplots_adjust(left=0.1) 

        fig.savefig(save_path)
        #plt.show()
        print(f"Saved explanations to {save_path}")

def get_ckpt_path(path):
    for elem in os.listdir(path):
       if os.path.isdir(os.path.join(path, elem)) and "checkpoint" in elem:
           return os.path.join(path, elem)
    return path 

if __name__ == "__main__":
    
    from k_fold_models import resnet_model, vit_model, resnet_vit_model
    from datasets import load_dataset

    gc.collect()
    empty_cache()

    output_dir = "explainability_results"
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    #Load dataset
    cwd = os.getcwd()
    data_dir = os.path.join(cwd, "kaggle-db-malaria")
    dataset = load_dataset("imagefolder", data_dir=data_dir, drop_labels=False)["train"]
    label2id, id2label, num_labels = label_setting(dataset)
    preprocess_val = make_preprocess_val()
    dataset.set_transform(preprocess_val)

    #Add filepaths to images
    # The images are loaded from files; get the list of all filepaths in the same order
    from pathlib import Path
    import itertools

    filepaths = []
    for id, label in id2label.items():
        print(f"Class ID: {id}, Label: {label}")
        root_dir = Path(data_dir + os.sep + label)
        files = itertools.chain(
            root_dir.rglob("*.png"),
            root_dir.rglob("*.tif"),
        )
        filepaths_label = sorted([str(p) for p in files])  # adjust extension if needed
        filepaths_label = [fp for fp in filepaths_label if f"{os.sep}{label}{os.sep}" in fp]
        filepaths.extend(filepaths_label)
    print(f"Total filepaths collected: {len(filepaths)}, Dataset size: {len(dataset)}")
    
    #def add_filepath(example, idx):
    #    example["filepath"] = filepaths[idx]
    #    print(f"Added filepath for index {idx}: {filepaths[idx]}")
    #    return example
    
    #dataset = dataset.map(add_filepath, with_indices=True)
    dataset = dataset.add_column("filepath", filepaths)
    print(f"Filepaths added to dataset examples.")

    #Load models
    print("Loading models...")
    path_models = os.path.join(cwd, "results")

    model_names = ["resnet", "vit", "resnet-vit"]
    model_paths = {}
    for name in model_names:
        path_models_fold1 = get_ckpt_path(os.path.join(path_models, f"{name}-fold3"))
        model_paths[name] = path_models_fold1

    pretrained_resnet = resnet_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label)
    resnet = pretrained_resnet.from_pretrained(model_paths["resnet"])
    
    pretrained_vit = vit_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label)
    vit = pretrained_vit.from_pretrained(model_paths["vit"])

    resvit = resnet_vit_model(
                    num_labels=num_labels,
                    label2id=label2id,
                    id2label=id2label
    ).from_pretrained(model_paths["resnet-vit"])
           
    resvit = resvit.from_pretrained(model_paths["resnet-vit"], num_labels=num_labels)

    models = {
        "resnet": resnet,
        "vit": vit,
        "resnet-vit": resvit
    }

    # Get explanations
    get_models_explainations(models, dataset, id2label, output_dir)
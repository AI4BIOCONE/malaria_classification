import os
import numpy as np
from datasets import concatenate_datasets, load_dataset
from k_fold_models import resnet_model, vit_model, resnet_vit_model
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.flop_counter import FlopCounterMode
from k_fold_retraining import *

def get_flops(model, inputs):

    is_train = model.training
    model.eval()
    flop_counter = FlopCounterMode(display=False)

    with flop_counter:
        _ = model(*inputs)

    total_flops = flop_counter.get_total_flops()

    if is_train:
        model.train()
    return total_flops

def get_params(model):
    params = sum(p.numel() for p in model.parameters())
    active_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return params, active_params

def count_params_flops(models, inputs):
    results = {}
    for model_name, model in models.items():
        results[model_name] = {}
        results[model_name]["n_params"], results[model_name]["active_params"] = get_params(model)
        results[model_name]["n_flops"] = get_flops(model, inputs)
    return results

def main():

    cwd = os.getcwd()
    data_dir = os.path.join(cwd, "kaggle-db-malaria")
    data_dir2 = os.path.join(cwd, 'db-malaria-patches')
    dataset = load_dataset("imagefolder", data_dir=data_dir, drop_labels=False)['train']
    dataset2 = load_dataset("imagefolder", data_dir=data_dir2, drop_labels=False)['train']
    dataset = dataset.map(add_subjectid, batched=True, batch_size=32)
    dataset2 = dataset2.map(add_subjectid, batched=True, batch_size=32)
    full_ds = concatenate_datasets([dataset, dataset2])

    label2id, id2label, num_labels = label_setting(full_ds)
    
    k_folds = 5
    skf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=42)

    preprocess_train = make_preprocess_train()
    preprocess_val = make_preprocess_val()

    # array con le label del dataset
    labels = np.array(full_ds["label"])
    groups = np.array(full_ds["subject_id"])
    indexes = np.zeros(len(labels))

    print("Number of unknown subject-ids: ", np.sum(groups == None))

    models = ["resnet", "vit", "resnet-vit"]
    models_dict = {}
    for chosen_model in models:
        
        print(chosen_model)
        for fold, (train_idx, val_idx) in enumerate(skf.split(indexes, labels, groups)):

            print(f"===== Fold {fold+1}/{k_folds} =====")

            train_ds = full_ds.select(train_idx)
            val_ds = full_ds.select(val_idx)
            train_ds.set_transform(preprocess_train)
            val_ds.set_transform(preprocess_val)
            
            torch_ds = train_ds.with_format("torch", columns=["label"])
            labels_t = torch_ds[:]['label']
            
            print("Computing class weights")
            class_weights = compute_class_weights(labels_t)
            num_labels = len(class_weights)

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
               
    
    example = val_ds[0]["image"]
    input_tensor = preprocess_val({"image": [example.copy()]})["pixel_values"][0].unsqueeze(0)
    inputs = (input_tensor,)  # Tuple for model(*inputs)
    device = next(model.parameters()).device
    inputs = [input.to(device) for input in inputs]
    results = count_params_flops(models_dict, inputs)        
    print(results)
        
if __name__ == "__main__":
    main()
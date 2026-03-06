from torchmetrics.classification import MulticlassCalibrationError
import os
from torch.utils.data import DataLoader
import numpy as np
from datasets import concatenate_datasets, load_dataset
from k_fold_models import resnet_model, vit_model, resnet_vit_model
from sklearn.model_selection import StratifiedGroupKFold
from k_fold_retraining import *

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

    print("Number of unknown subject-ids: ", np.sum(groups == None))

    models_dict = {}
    models = ["resnet-vit"]
    ece_values = {}

    for chosen_model in models:
        
        print(chosen_model)
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels, groups)):

            print(f"===== Fold {fold+1}/{k_folds} =====")

            train_ds = full_ds.select(train_idx)
            val_ds = full_ds.select(val_idx)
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
            
        ece_module = MulticlassCalibrationError(num_labels, norm="l1")

        val_loader = DataLoader(val_ds, batch_size = 8, collate_fn=collate_fn)

        values = []
        for batch in val_loader:
            image = batch["pixel_values"]
            target = batch["labels"]
            pred = model(image)
            logits = pred.logits
            metric = ece_module(logits, target)
            values.append(metric)

        fig, ax = ece_module.plot(values)
        path = f"results/ECE_{model_name}.png"
        fig.savefig(path, dpi=600)

        ece_values[model_name] = np.mean(values)

    print(ece_values)

if __name__ == "__main__":

    main()
import os
import sys
import torch
import json
import numpy as np
from datasets import concatenate_datasets, load_dataset
from collections import defaultdict
from k_fold_models import resnet_model, vit_model, resnet_vit_model
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    ToTensor,
    RandomVerticalFlip,
)
from transformers import TrainingArguments, Trainer
from torch import nn
from transformers import EarlyStoppingCallback
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt 
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, roc_auc_score, confusion_matrix, f1_score, precision_score, recall_score, multilabel_confusion_matrix

from pathlib import Path
from transformers import TrainerCallback
import csv
from scipy import stats 
import os 
from transformers import Trainer
import time 

cwd = os.getcwd()
sep = os.sep

def label_setting(dataset):
    labels = dataset.features["label"].names
    label2id, id2label = dict(), dict()
    for i, label in enumerate(labels):
        label2id[label] = i
        id2label[i] = label
    return label2id, id2label, len(labels)

def specificity_score(y_true, y_pred, average="macro"):

    mcm = multilabel_confusion_matrix(y_true, y_pred)
    tn = mcm[:, 0, 0]
    fp = mcm[:, 0, 1]
    per_class = tn / (tn + fp + 1e-8)
    if average == "macro":
        return per_class.mean()
    return per_class


def make_preprocess_train():
    def preprocess(example_batch):
        normalize = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        train_transforms = Compose([
            RandomResizedCrop(1024, scale=(0.5, 1.0)),
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
            ToTensor(),
            normalize,
        ])
        example_batch["pixel_values"] = [
            train_transforms(image.convert("RGB")) for image in example_batch["image"]
        ]
        return example_batch
    return preprocess


def make_preprocess_val():
    def preprocess(example_batch):
        normalize = Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        val_transforms = Compose([
            RandomResizedCrop(1024, scale=(0.5, 1.0)),
            ToTensor(),
            normalize,
        ])
        example_batch["pixel_values"] = [
            val_transforms(image.convert("RGB")) for image in example_batch["image"]
        ]
        return example_batch
    return preprocess

def plot_confusion_matrices(models):
   
    N = len(list(models.keys()))
    fig, axs = plt.subplots(1, N, figsize=(18, 5))
    fig.suptitle("Compare Confusion Matrices")
    for i, (model_name, eval_pred) in enumerate(models.items()):
        logits, labels = eval_pred
        predictions = logits.argmax(axis=-1)
        cm = confusion_matrix(predictions=predictions, references=labels)
        ConfusionMatrixDisplay(cm).plot(ax=axs[i], cmap="Blues", values_format="d")
        axs[i].set_title(f"Model: {model_name}")

    plt.tight_layout()
    fig.savefig("cmap_comparision_finetuning.png", dpi=600)
    plt.show()

def per_class_metrics(eval_pred): 

    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)

    results = {}
    results["precision-perclass"] = precision_score(y_pred=predictions, y_true=labels, average=None)
    results["recall-perclass"] = recall_score(y_pred=predictions, y_true=labels, average=None)
    results["f1-perclass"] = f1_score(y_pred=predictions, y_true=labels, average=None)
    #results["specificity-perclass"] = specificity_score(y_pred=predictions, y_true=labels, average=None)
    return results


def compute_metrics(eval_pred):

    logits, labels = eval_pred
    torch_logits = torch.from_numpy(logits)
    probs = torch.nn.functional.softmax(torch_logits, dim=-1)
    predictions = logits.argmax(axis=-1)

    results = {}
    results["accuracy"] = accuracy_score(labels, predictions)
    results["auc"] = roc_auc_score(labels, probs, multi_class="ovr", average="macro")

    return results

def final_metrics(eval_pred):

    logits, labels = eval_pred
    torch_logits = torch.from_numpy(logits)
    probs = torch.nn.functional.softmax(torch_logits, dim=-1)
    predictions = logits.argmax(axis=-1)

    results = {}
    results["accuracy"] = accuracy_score(labels, predictions)
    results["auc"] = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    results["f1score"] = f1_score(labels, predictions, average="macro")
    results["precision"] = precision_score(labels, predictions, average="macro")
    results["recall"] = recall_score(labels, predictions,average="macro")

    perclass_results = per_class_metrics(eval_pred)
    for name, value in perclass_results.items():
        results[name] = value

    cm = confusion_matrix(labels, predictions)
    results["confusion_matrix"] = str(cm)

    return results

class LogitsModelWrapper(nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model

    def forward(self, *args, **kwargs):
        return self.hf_model(*args, **kwargs).logits


def get_example_by_class(dataset, target_class_id):
    for example in dataset:
        if example["label"] == target_class_id:
            return example["image"]
    return None


def compute_class_weights(labels):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    unique_classes, counts = torch.unique(labels.to(device), return_counts = True)
    num_classes = len(unique_classes)
    total = torch.sum(counts)
    weights = [total / (num_classes * c) for c in counts]
    weights = torch.tensor(weights)
    return weights

class CustomTrainer(Trainer):

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=0):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        weight = self.class_weights.to(logits.device)
        loss_fct = nn.CrossEntropyLoss(weight=weight)

        if logits.ndim == 3:
            B, T, C = logits.shape
            logits = logits.view(-1, C)
            labels = labels.view(-1)
        elif logits.ndim == 2:
            pass
        else:
            raise ValueError(f"Unexpected logits shape: {logits.shape}")

        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss
    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # ── Standard eval loop ──────────────────────────────────────
        self._memory_tracker.start()
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        eval_loop = (
            self.prediction_loop
            if self.args.use_legacy_prediction_loop
            else self.evaluation_loop
        )

        # Val metrics
        eval_output = eval_loop(
            eval_dataloader,
            description="Evaluation",
            prediction_loss_only=True if self.compute_metrics is None else None,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        # ── Train metrics (extra forward pass) ──────────────────────
        train_dataloader = self.get_train_dataloader()
        train_output = eval_loop(
            train_dataloader,
            description="Train Evaluation",
            prediction_loss_only=True if self.compute_metrics is None else None,
            ignore_keys=ignore_keys,
            metric_key_prefix="train",
        )

        # Merge and log both
        all_metrics = {**train_output.metrics, **eval_output.metrics}
        self.log(all_metrics)

        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, all_metrics
        )
        self._memory_tracker.stop_and_update_metrics(eval_output.metrics)

        return all_metrics
    
class MetricsPlotCallback(TrainerCallback):

    def __init__(self, output_dir=".", class_names=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = class_names

        self.epochs = []
        # Val
        self.eval_losses, self.eval_aucs, self.eval_accs = [], [], []
        # Train
        self.train_losses_epoch, self.train_aucs, self.train_accs = [], [], []
        #self.per_class_aucs = {"train": {}, "eval": {}}

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return
        epoch = metrics.get("epoch", len(self.epochs) + 1)
        self.epochs.append(epoch)

        # Val
        self.eval_losses.append(metrics.get("eval_loss", float("nan")))
        self.eval_aucs.append(metrics.get("eval_auc", float("nan")))
        self.eval_accs.append(metrics.get("eval_accuracy", float("nan")))

        # Train
        self.train_losses_epoch.append(metrics.get("train_loss", float("nan")))
        self.train_aucs.append(metrics.get("train_auc", float("nan")))
        self.train_accs.append(metrics.get("train_accuracy", float("nan")))

        # Per-class AUCs
        """
        if self.class_names:
            for split in ("train", "eval"):
                for name in self.class_names:
                    key = f"{split}_auc_{name}"
                    self.per_class_aucs[split].setdefault(name, [])
                    self.per_class_aucs[split][name].append(
                        metrics.get(key, float("nan"))
                    )
        """

    def on_train_end(self, args, state, control, **kwargs):
        self._plot_curves()
        print(f"[MetricsPlotCallback] Saved to {self.output_dir}/training_curves.png")

    def _plot_curves(self):
        ep = self.epochs
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # ── Loss ──────────────────────────────────────────────────
        axes[0].plot(ep, self.train_losses_epoch, "o-", label="Train Loss")
        axes[0].plot(ep, self.eval_losses, "s--",  label="Val Loss")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        # ── Macro AUC ─────────────────────────────────────────────
        axes[1].plot(ep, self.train_aucs, "o-", label="Train Macro AUC")
        axes[1].plot(ep, self.eval_aucs,  "s--", label="Val Macro AUC")
        axes[1].set_title("Macro AUC (OvR)"); axes[1].set_xlabel("Epoch")
        axes[1].set_ylim(0.0, 1.02)
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        # ── Accuracy ──────────────────────────────────────────────
        axes[2].plot(ep, self.train_accs, "o-", label="Train Accuracy")
        axes[2].plot(ep, self.eval_accs,  "s--", label="Val Accuracy")
        axes[2].set_title("Accuracy"); axes[2].set_xlabel("Epoch")
        axes[2].set_ylim(0.0, 1.02)
        axes[2].legend(); axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(self.output_dir / "training_curves_finetuning.png", dpi=150, bbox_inches="tight")
        plt.close()

def final_df_meanstd(model_name, all_metrics):
    
    final_results = defaultdict(list)
    for m in all_metrics:
        for k, v in m.items():
            if isinstance(v, (int, float)):
                final_results[k].append(v)

    summary = {}
    print("===== Cross-validation results =====")
    for k, values in final_results.items():
        mean = np.mean(values)
        std = np.std(values)
        summary[k] = {"mean": float(mean), "std": float(std)}
        print(f"{k}: {mean:.4f} ± {std:.4f}")

    # salvataggio risultati in JSON e CSV
    os.makedirs("results", exist_ok=True)
    with open(f"results_finetuning/{model_name}cv_results.json", "w") as f:
        json.dump({"folds": all_metrics, "summary": summary}, f, indent=4)

    import csv
    with open(f"results_finetuning/{model_name}cv_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        header = ["metric", "mean", "std"]
        writer.writerow(header)
        for k, stats in summary.items():
            writer.writerow([k, stats["mean"], stats["std"]])
    
def ci_from_folds(fold_values, confidence=0.95):

    n = len(fold_values)
    mean = np.mean(fold_values)
    se = stats.sem(fold_values)
    t_crit = stats.t.ppf((1+confidence)/2, df=n-1)
    margin = t_crit * se
    return mean, mean-margin, mean+margin

def report_metrics_with_ci(metrics_dict, confidence=0.95, decimals=4):

    results = {}
    fmt = f".{decimals}f"
 
    for model, metric_vals in metrics_dict.items():
        results[model] = {}
        for metric, fold_vals in metric_vals.items():
            mean, lo, hi = ci_from_folds(fold_vals, confidence)
            ci_str = f"{mean:{fmt}} [{lo:{fmt}},{hi:{fmt}}]"
            results[model][metric] = {
                "mean": round(mean, decimals),
                "ci_lower": round(lo, decimals),
                "ci_upper": round(hi, decimals),
                "ci_str": ci_str
            }
    return results

def collate_fn_vit(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch])
    return {"pixel_values": pixel_values, "labels": labels, "interpolate_pos_encoding": True}

def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = torch.tensor([b["label"] for b in batch])
    return {"pixel_values": pixel_values, "labels": labels}

def subjectid_frompath(path):
    filename = path.split(os.sep)[-1]
    if "db-malaria-patches" in path:
        subject_id = filename.split("_")[1]
    else:
        subject_id = filename.split("-")[0] + filename.split("-")[1]
    return subject_id
        
def add_subjectid(examples):
    paths = [img.filename if hasattr(img, "filename") else None for img in examples["image"]]
    subject_ids = [subjectid_frompath(path) if path is not None else None for path in paths]
    return {"subject_id": subject_ids}

def main():
    if len(sys.argv) != 2:
        print("Errors: number of args.")
        return

    demo = False
    k_folds = 5
    epochs = 100 

    chosen_model = sys.argv[1]
    cwd = os.getcwd()
    data_dir = os.path.join(cwd, "kaggle-db-malaria")
    data_dir2 = os.path.join(cwd, 'db-malaria-patches')
    dataset = load_dataset("imagefolder", data_dir=data_dir, drop_labels=False)
    dataset2 = load_dataset("imagefolder", data_dir=data_dir2, drop_labels=False)       
    dataset = dataset.map(add_subjectid, batched=True, batch_size=32)
    dataset2 = dataset2.map(add_subjectid, batched=True, batch_size=32)
    full_ds = concatenate_datasets([dataset["train"], dataset2["train"]])
    print(full_ds)

    label2id, id2label, num_labels = label_setting(full_ds)
    if demo: 
        limit = 20
        epochs = 2
        k_folds = 2
        full_ds = full_ds.shuffle(seed=42)
        full_ds = full_ds.select(range(limit))

    #skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    skf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=42)

    preprocess_train = make_preprocess_train()
    preprocess_val = make_preprocess_val()
    all_metrics = []
    metrics_dict = {}

    # array con le label del dataset
    labels = np.array(full_ds["label"])
    groups = np.array(full_ds["subject_id"])

    #print("Number of unknown subject-ids: ", np.sum(groups == None))
    print("Torch cuda is_available: ", torch.cuda.is_available())
    
    indexes = np.zeros(len(labels))
    #print(len(indexes), len(labels), len(groups))
    for fold, (train_idx, val_idx) in enumerate(skf.split(indexes, labels, groups)):
        print(f"===== Fold {fold+1}/{k_folds} =====")
        print(len(train_idx), len(val_idx))
        
        train_ds = full_ds.select(train_idx)
        val_ds = full_ds.select(val_idx)
        train_ds.set_transform(preprocess_train)
        val_ds.set_transform(preprocess_val)

        torch_ds = train_ds.with_format("torch", columns=["label"])
        labels_t = torch_ds[:]['label']
        
        print("Computing class weights")
        class_weights = compute_class_weights(labels_t)
        num_labels = len(class_weights)
        print(class_weights)

        if "resnet-vit" in chosen_model:
            pretrained_resnet = resnet_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=True)
            pretrained_vit = vit_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=True)
            model = resnet_vit_model(
                num_labels=num_labels,
                pretrained_resnet=pretrained_resnet,
                pretrained_vit=pretrained_vit,
                label2id=label2id,
                id2label=id2label
            )
        elif "resnet" in chosen_model:
            model = resnet_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=True)
        elif "vit" in chosen_model:
            model = vit_model(num_labels=num_labels, image_size=1024, label2id=label2id, id2label=id2label, pretrained=True)
        else:
            raise ValueError(f"Unknown model: {chosen_model}")

        model_name = f"{chosen_model.split('/')[-1]}-fold{fold+1}"
        model_path = f"results_finetuning/{model_name}"
        if os.path.exists(model_path) and "checkpoint" in os.listdir(model_path)[0]:
            checkpoint_path = cwd + os.sep + model_path + os.sep + os.listdir(model_path)[0]
        else:
            checkpoint_path = None
                
        args = TrainingArguments(
            output_dir=f"results/{model_name}",
            remove_unused_columns=False,
            eval_strategy="epoch",
            logging_strategy="epoch",
            logging_dir = f"results/{model_name}/logs",
            save_strategy="epoch",
            learning_rate=1e-4,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=8,
            fp16=True,
            num_train_epochs=epochs,
            warmup_ratio=0.1,
            dataloader_drop_last=True,
            no_cuda=False,
            load_best_model_at_end=True,
            metric_for_best_model="eval_auc",
            lr_scheduler_type="polynomial",
            lr_scheduler_kwargs={"lr_end": 1e-6},
            save_total_limit=1,
            report_to="none",
            push_to_hub=False,
        )

        imgs_dir = cwd + sep + "imgs"
        metrics_callback = MetricsPlotCallback(output_dir=imgs_dir)
        earlystop_callback = EarlyStoppingCallback(early_stopping_patience=10, early_stopping_threshold=0.01)

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        trainer = CustomTrainer(
            model,
            args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            class_weights=class_weights,
            compute_metrics=compute_metrics,
            data_collator=collate_fn_vit if chosen_model == "vit" else collate_fn,
            callbacks=[metrics_callback, earlystop_callback]
        )
        print("Trainer device: ", trainer.args.device)
        print("Trainer n_gpu: ", trainer.args.n_gpu)
        
        if checkpoint_path is not None:
            print("Loading checkpoint: ", checkpoint_path)
            model = model.from_pretrained(checkpoint_path) 
            trainer.model = model
        else:
            train_results = trainer.train()

        results = trainer.predict(val_ds)
        logits = results.predictions
        labels = results.label_ids
        metrics = final_metrics((logits, labels))

        print(f"Fold {fold+1} metrics: {metrics}")
        all_metrics.append(metrics)

        if chosen_model not in metrics_dict.keys():
            metrics_dict[chosen_model] = {}
        
        metrics_to_skip = ["confusion_matrix"]#, "precision-perclass", "f1-perclass", "recall-perclass"]     
        for metric_name, metric_value in metrics.items():
            if metric_name in metrics_to_skip:
                continue
            if "perclass" in metric_name:
                metric_name = metric_name.split("-")[0]
                for class_id, value in enumerate(metric_value):
                    name = metric_name + "-" + str(class_id) 
                    if name not in metrics_dict[chosen_model].keys():
                        metrics_dict[chosen_model][name] = []
                    metrics_dict[chosen_model][name].append(value)
            else:
                if metric_name not in metrics_dict[chosen_model].keys():
                    metrics_dict[chosen_model][metric_name] = []                    
                metrics_dict[chosen_model][metric_name].append(metric_value)

        
    
    results = report_metrics_with_ci(metrics_dict, confidence=0.95, decimals=4)
    with open(f"results_finetuning/{chosen_model}cv_results_ci_finetuning.csv", "w", newline="") as f:
        writer = csv.writer(f)
        header = ["metric", "CI-0.95"]
        writer.writerow(header)
        results_model = results[chosen_model]
        for metric_name, r in results_model.items():
            ci_str = r["ci_str"]
            writer.writerow([metric_name, ci_str])
    print(results)

    #final_df_meanstd(chosen_model, all_metrics):
    
if __name__ == "__main__":
    main()

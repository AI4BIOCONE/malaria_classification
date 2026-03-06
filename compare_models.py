import os
import torch
import numpy as np
from datasets import concatenate_datasets, load_dataset
from k_fold_models import resnet_model, vit_model, resnet_vit_model
from transformers import TrainingArguments
from torch import nn
from transformers import EarlyStoppingCallback
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt 
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score
from MLstatkit import Delong_test
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from k_fold_retraining import *
import pandas as pd

def statistical_tests(y_true_folds, probA_folds, probB_folds, predA_folds, predB_folds, class_names=None, alpha=0.05, correction="holm"):
    
    # Check and handle empty folds
    if not y_true_folds:
        raise ValueError("No data in folds: y_true_folds is empty")
    
    # Validate each is a sequence of arrays
    for name, folds in [("y_true", y_true_folds), ("probA", probA_folds), ("probB", probB_folds), 
                        ("predA", predA_folds), ("predB", predB_folds)]:
        if not folds or not all(hasattr(f, 'shape') for f in folds):
            raise ValueError(f"{name}_folds is empty or contains non-arrays")
        
    y_true = np.concatenate(y_true_folds, axis=0)
    classes = np.unique(y_true)

    proba_A = np.concatenate(probA_folds, axis=0)
    proba_B = np.concatenate(probB_folds, axis=0)
    pred_A = np.concatenate(predA_folds, axis=0)
    pred_B = np.concatenate(predB_folds, axis=0)
    print(y_true.shape, proba_A.shape, proba_B.shape, pred_A.shape, pred_B.shape)

    #per-class delong 
    delong_results = []
    for i, cls in enumerate(classes):

        binary_labels = (y_true == cls).astype(int)
        result = Delong_test(binary_labels, proba_A[:, i], proba_B[:, i])
        print(result)
        z, p = result[0], result[1]  # Extract z and p safely

        auc_A = roc_auc_score(binary_labels, proba_A[:, i])
        auc_B  = roc_auc_score(binary_labels, proba_B[:, i])
        delong_results.append(
            {
                "class": cls,
                "aucA": auc_A,
                "aucB": auc_B,
                "deltaAUC": round(auc_A-auc_B, 4),
                "z": round(float(z), 4), 
                "p_delong_raw": float(p)
            }
        )

    #holm-bonferroni correction accross K = 5 DELONG TESTS
    raw_p_delong = [r["p_delong_raw"] for r in delong_results]
    _, p_corr_delong, _, _ = multipletests(raw_p_delong, method=correction)
    for r, p_corr in zip(delong_results, p_corr_delong):
        r["p_corrected"] = round(float(p_corr), 4)
        r["significant"] = bool(p_corr < alpha)
    
    #McNemar global 

    correct_A = (pred_A == y_true)
    correct_B = (pred_B == y_true)
    
    n00 = np.sum(correct_A & correct_B)
    n01 = np.sum(correct_A & ~correct_B)
    n10 = np.sum(~correct_A & correct_B)
    n11 = np.sum(~correct_A & ~correct_B)
    table_global = np.array([[n00, n01],[n10, n11]])

    off_diag = n01+n10
    exact = off_diag < 25 
    mn_global = mcnemar(table_global, exact=exact, correction=not exact)
    statistic, pvalue = mn_global.statistic, mn_global.pvalue
    mcnemar_global = {
        "statistic": statistic,
        "p_value": pvalue,
        "method": "extact binomial" if exact else "chi-square w/ continuity correction",
        "significant": bool(pvalue < alpha)
    }

    return delong_results, mcnemar_global

def plot_confusion_matrices(cm_matrices, fold = 1):

    N = len(list(cm_matrices.keys()))
    fig, axs = plt.subplots(1, N, figsize=(18, 5))
    for i, (model_name, cm) in enumerate(cm_matrices.items()):
        ConfusionMatrixDisplay(cm).plot(ax=axs[i], cmap="Blues", values_format="d")
        axs[i].set_title(f"Model: {model_name}", fontsize = 18, weight="bold")
        # Set font size and bold for values
        for text in axs[i].texts:
           text.set_fontsize(14)
           text.set_fontweight('bold')
        # Customize labels and title
        axs[i].set_xlabel('Predicted', fontsize=16, fontweight='bold')
        axs[i].set_ylabel('Actual', fontsize=16, fontweight='bold')
        # Tick labels
        axs[i].tick_params(axis='both', labelsize=12)

    plt.tight_layout(pad=2.0)
    fig.savefig(f"imgs/confusion_matrix_{fold}.png", dpi=600)
    plt.show()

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
    all_metrics = []

    # array con le label del dataset
    labels = np.array(full_ds["label"])
    groups = np.array(full_ds["subject_id"])
    indexes = np.zeros(len(labels))
    
    print("Number of unknown subject-ids: ", np.sum(groups == None))

    cms = {}
    preds = {}
    probs = {} 
    trues_folds = {}
    models = ["resnet", "vit", "resnet-vit"]
    metrics_dict = {}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(indexes, labels, groups)):    
        
        train_ds = full_ds.select(train_idx)
        val_ds = full_ds.select(val_idx)
        train_ds.set_transform(preprocess_train)
        val_ds.set_transform(preprocess_val)
            
        torch_ds = train_ds.with_format("torch", columns=["label"])
        labels_t = torch_ds[:]['label']

        print("Computing class weights")
        class_weights = compute_class_weights(labels_t)
        num_labels = len(class_weights)

        for chosen_model in models:
          
            if chosen_model not in cms.keys():
                cms[chosen_model] = {}
            if chosen_model not in metrics_dict.keys():
                metrics_dict[chosen_model] = {}
            if chosen_model not in preds.keys():
                preds[chosen_model] = []
            if chosen_model not in probs.keys():
                probs[chosen_model] = []
            if chosen_model not in trues_folds.keys():
                trues_folds[chosen_model] = []

            print(f"===== Fold {fold+1}/{k_folds} =====")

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
            
            args = TrainingArguments(
                remove_unused_columns=False,
                per_device_eval_batch_size=32,
                num_train_epochs=0,
                metric_for_best_model="eval_auc",
                save_total_limit=1,
                push_to_hub=False,
            )

            print("Loading checkpoint: ", checkpoint_path)
            model = model.from_pretrained(checkpoint_path) 

            trainer = CustomTrainer(
                model,
                args,
                train_dataset=train_ds,
                eval_dataset=val_ds,
                class_weights=class_weights,
                compute_metrics=compute_metrics,
                data_collator=collate_fn,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=30, early_stopping_threshold=0.01)]
            )
               
            results = trainer.predict(val_ds)
            logits = results.predictions
            labels_t = results.label_ids
            trues_folds[chosen_model].append(labels_t)
            metrics = final_metrics((logits, labels_t))
            cms[chosen_model][fold] = metrics["confusion_matrix"]
            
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

            torch_logits = torch.from_numpy(logits)
            logits_softmax = torch.nn.functional.softmax(torch_logits, dim=-1).cpu().detach().numpy()
            predictions = logits.argmax(axis=-1)

            preds[chosen_model].append(predictions)
            probs[chosen_model].append(logits_softmax)
            
    results = report_metrics_with_ci(metrics_dict, confidence=0.95, decimals=4)
        
    for chosen_model in results.keys():
        with open(f"results/{chosen_model}cv_results_ci.csv", "w", newline="") as f:
            writer = csv.writer(f)
            header = ["metric", "CI-0.95"]
            writer.writerow(header)
            results_model = results[chosen_model]
            for metric_name, r in results_model.items():
                ci_str = r["ci_str"]
                writer.writerow([metric_name, ci_str]) 

    compare_couples = (
                        ("resnet", "vit"),
                        ("resnet", "resnet-vit"),
                        ("vit", "resnet-vit")
                    )
    delong_all = {}
    mcnemar_all = {}
    for modelA, modelB in compare_couples:
        probA_folds = probs[modelA]
        probB_folds = probs[modelB]
        predA_folds = preds[modelA]
        predB_folds = preds[modelB] 
        trues = trues_folds[modelA] #its the same of modelB
        delong_results, mcnemar_global = statistical_tests(trues, probA_folds, probB_folds, predA_folds, predB_folds, class_names=None, alpha=0.05, correction="holm")
        delong_all[f"{modelA}vs{modelB}"] = delong_results
        mcnemar_all[f"{modelA}vs{modelB}"] = mcnemar_global
        
    print(delong_all)
    print(mcnemar_all)

    # Save the dict as text (string‑like representation)
    with open("results/delong_all.txt", "w") as f:
        f.write(str(delong_all))
    # Save the dict as text (string‑like representation)
    with open("results/mcnemar_all.txt", "w") as f:
        f.write(str(mcnemar_all))
        
    for fold in range(k_folds):
        cms_fold = {model_name: cm for model_name, fold_cms in cms.items() for fold_iter, cm in fold_cms.items() if fold_iter == fold}
        plot_confusion_matrices(cms_fold, fold=fold)   

if __name__ == "__main__":
    main()

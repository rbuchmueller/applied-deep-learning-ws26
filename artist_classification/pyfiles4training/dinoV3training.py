"""
Second training file for the wikiart artist classifier.
Now the full DINOv3 model is trained, not just the last layer like before.
Needs the trained linear model from train_linear_probe.py first.
Run this file on the gpu server.
"""

import random
import csv
import json
from pathlib import Path

import torch
import timm
from torch import nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tqdm.auto import tqdm
from pathlib import Path


print("Starting the fine tuning file")
print("PyTorch version:", torch.__version__)

# checking gpu again, should be there this time
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No gpu found, need to run this on the datalab gpu")

# same seed as the first model
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# mixed precision so the model fits in memory
precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(precision == torch.float16))
print("Using mixed precision:", precision)



project = Path(__file__).resolve().parent.parent
cache = project / "data" / "raw" / "hf_cache"
cache.mkdir(parents=True, exist_ok=True)

print("Loading paintings again...")
allData = load_dataset("huggan/wikiart", cache_dir=str(cache))["train"]
print("Original number of paintings:", len(allData))

unknown_id = allData.features["artist"].str2int("Unknown Artist")
known = allData.filter(lambda a: a != unknown_id, input_columns=["artist"])
print("After removing Unknown Artist:", len(known))

# the numbers dont start at 0 anymore so make own numbers
old_ids = sorted(set(known["artist"]))
artist_numbers = {}
names = []
for i, old in enumerate(old_ids):
    artist_numbers[old] = i
    names.append(allData.features["artist"].int2str(old))

n_artists = len(names)
print("Number of artists:", n_artists)
print("First few artists:", names[:5])
if len(known) != 39530 or n_artists != 128:
    raise ValueError("Wrong amount of paintings or artists")

# use the very same split as before!!
split_path = project / "data" / "processed" / "split_indices.pt"
if not split_path.exists():
    raise FileNotFoundError(split_path)

savedSplits = torch.load(split_path, map_location="cpu", weights_only=True)
splits = {}
for name in ["train", "val", "test"]:
    splits[name] = torch.as_tensor(savedSplits[name], dtype=torch.long)
    print(name, "number of paintings:", len(splits[name]))

all_numbers = torch.cat([splits["train"], splits["val"], splits["test"]])
print("Total split length:", len(all_numbers))
print("Different indices:", len(torch.unique(all_numbers)))
if len(all_numbers) != len(known) or len(torch.unique(all_numbers)) != len(known):
    raise ValueError("The train and test splits are not right")
if all_numbers.min() < 0 or all_numbers.max() >= len(known):
    raise ValueError("Painting index is not in the dataset")


class MyPaintings(Dataset):
    def __init__(self, data, numbers, change_image):
        self.data = data
        self.numbers = numbers
        self.change_image = change_image

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        number = int(self.numbers[i])
        row = self.data[number]
        picture = row["image"].convert("RGB")
        picture = self.change_image(picture)
        artist = artist_numbers[int(row["artist"])]
        return picture, artist, number


# this time the backbone also learns, not frozen
model_name = "vit_base_patch16_dinov3.lvd1689m"


class MyArtistModel(nn.Module):
    def __init__(self, number_of_artists):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, number_of_artists)

    def forward(self, pictures):
        features = self.backbone(pictures)
        answer = self.head(features)
        return answer


print("Loading pretrained DINOv3 model")
model = MyArtistModel(n_artists)

# use the weights from the first linear model
first_model = project / "checkpoints" / "linear_probe_best.pt"
print("Loading old classifier from", first_model)
linear_probe = torch.load(first_model, map_location="cpu", weights_only=True)
if linear_probe["class_names"] != names:
    raise ValueError("Artists are not in the same order as the first model")
if linear_probe["backbone"] != model_name:
    raise ValueError("DINOv3 version is not the same")
model.head.load_state_dict(linear_probe["model_state"])
print("Loaded the previous linear classifier weights")

# no random image augmentation for this experiment
imageSettings = timm.data.resolve_model_data_config(model.backbone)
change_image = timm.data.create_transform(**imageSettings, is_training=False)
model = model.to(device)
print("Feature size:", model.backbone.num_features)
print("Number of trainable weights:", sum(p.numel() for p in model.parameters() if p.requires_grad))

loaders = {}
for part in ["train", "val", "test"]:
    painting_data = MyPaintings(known, splits[part], change_image)
    loaders[part] = DataLoader(
        painting_data,
        batch_size=8,  # smaller then before because now everything is trained
        shuffle=(part == "train"),
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    print("Loader", part, "has", len(loaders[part]), "batches")

loss_func = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(
    [
        {"params": model.backbone.parameters(), "lr": 0.00001},
        {"params": model.head.parameters(), "lr": 0.0001},
    ],
    weight_decay=0.01,
)
# learning rate changes after each epoch
learning_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)


@torch.inference_mode()
def check_model(loader, save_predictions=False):
    model.eval()
    right = 0
    right5 = 0
    total = 0
    matrix = torch.zeros((n_artists, n_artists), dtype=torch.long)
    probabilities = []
    true_labels = []
    painting_numbers = []

    for pictures, labels, numbers in loader:
        pictures = pictures.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=precision):
            outputs = model(pictures)

        outputs = outputs.float()
        guesses = outputs.argmax(dim=1)
        top_five = outputs.topk(k=min(5, n_artists), dim=1).indices
        right += (guesses == labels).sum().item()
        right5 += (top_five == labels[:, None]).any(dim=1).sum().item()
        total += len(labels)

        # count the correct and wrong predictions for every artist
        positions = (labels * n_artists + guesses).long()
        counts = torch.bincount(positions, minlength=n_artists * n_artists)
        matrix += counts.reshape(n_artists, n_artists).cpu()

        if save_predictions:
            probabilities.append(torch.softmax(outputs, dim=1).cpu())
            true_labels.append(labels.cpu())
            painting_numbers.append(numbers.cpu())

    correct_for_each = matrix.diag().float()
    actual = matrix.sum(1).float()
    predicted = matrix.sum(0).float()
    f1_for_artists = 2 * correct_for_each / (actual + predicted).clamp_min(1)
    f1 = f1_for_artists.mean().item()
    scores = {"accuracy": right / total, "top5_accuracy": right5 / total, "macro_f1": f1}

    if save_predictions:
        return scores, {
            "probabilities": torch.cat(probabilities),
            "labels": torch.cat(true_labels),
            "indices": torch.cat(painting_numbers),
            "class_names": names,
        }
    return scores


results_folder = project / "results" / "finetune"
results_folder.mkdir(parents=True, exist_ok=True)
model_file = project / "checkpoints" / "dinov3_finetuned_best.pt"
model_file.parent.mkdir(parents=True, exist_ok=True)
history_file = results_folder / "history.csv"

best_f1 = -1
print("Starting the actual training")
print("10 epochs, batch size 8 and accumulate 4 batches")

with history_file.open("w", newline="") as logfile:
    writer = csv.DictWriter(
        logfile,
        fieldnames=["epoch", "train_loss", "val_accuracy", "val_top5", "val_macro_f1"],
    )
    writer.writeheader()

    for epoch in range(1, 11):
        model.train()
        opt.zero_grad(set_to_none=True)
        sum_loss = 0
        seen = 0
        number_of_batches = len(loaders["train"])

        for batch_no, (pictures, labels, _) in enumerate(tqdm(loaders["train"], desc=f"Epoch {epoch}/10")):
            pictures = pictures.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # we need to wait 4 batches before updating the weights
            # the last group can be less than 4 so need to check
            group_start = (batch_no // 4) * 4
            group_size = min(4, number_of_batches - group_start)

            with torch.autocast(device_type="cuda", dtype=precision):
                outputs = model(pictures)
                original_loss = loss_func(outputs, labels)
                loss = original_loss / group_size

            scaler.scale(loss).backward()
            sum_loss += original_loss.detach().float().item() * len(labels)
            seen += len(labels)

            if (batch_no + 1) % 4 == 0 or batch_no + 1 == number_of_batches:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

        avg_loss = sum_loss / seen
        val = check_model(loaders["val"])
        print("Epoch", epoch, "train loss", round(avg_loss, 4))
        print("val accuracy:", round(val["accuracy"], 4), "top 5:", round(val["top5_accuracy"], 4))
        print("val macro F1:", round(val["macro_f1"], 4))

        writer.writerow({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_accuracy": val["accuracy"],
            "val_top5": val["top5_accuracy"],
            "val_macro_f1": val["macro_f1"],
        })
        logfile.flush()

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save({
                "model_state": model.state_dict(),
                "class_names": names,
                "backbone": model_name,
                "epoch": epoch,
                "val_metrics": val,
                "seed": 42,
            }, model_file)
            print("Saved better checkpoint at epoch", epoch)

        learning_schedule.step()

print("Done training, loading best version now")
best = torch.load(model_file, map_location="cpu", weights_only=True)
model.load_state_dict(best["model_state"])
model.to(device)
test_scores, test_predictions = check_model(loaders["test"], save_predictions=True)

with (results_folder / "test_metrics.json").open("w") as f:
    json.dump({"best_epoch": best["epoch"], **test_scores}, f, indent=2)

torch.save(test_predictions, results_folder / "test_predictions.pt")
print("Best epoch:", best["epoch"])
print("Test accuracy:", round(test_scores["accuracy"], 4))
print("Test top-5:", round(test_scores["top5_accuracy"], 4))
print("Test macro F1:", round(test_scores["macro_f1"], 4))
print("Saved at", model_file)
print("Results folder:", results_folder)

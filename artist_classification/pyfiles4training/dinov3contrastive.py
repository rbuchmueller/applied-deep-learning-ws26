"""
Supervised contrastive learning with  2 paintings per artist per batch

Run these for the two experiments:
python -u src/train_supcon.py --run-name m1_ce_control --supcon-weight 0
python -u src/train_supcon.py --run-name m1_supcon --supcon-weight 0.05

also use a smoke test to check if script is working
python -u src/train_supcon.py --smoke-test
"""

import argparse
import random
import math
import json
import csv
from pathlib import Path
import numpy as np
import torch
import timm
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from datasets import load_dataset
from tqdm.auto import tqdm
from pathlib import Path



# parse the inputs aso providing standard inputs, see commands above
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", default="m1_supcon")
parser.add_argument("--supcon-weight", type=float, default=0.05)
args = parser.parse_args()


# parameter settings and justification mostly kept from the previous tests:
# 5 epochs should be enough since DINO was already trained before
# small batch size because the GPU doesnt have that much memory
# also need 2 paintings per artist for constrastive learning strategy
# learning rates are quite low so we dont change the pretrained model too much
# temperature and contrastive weight were chosen as starting values but should be looked at more in the future
# using seed 42 to get somewhat reproducable results

temperature = 0.1
epochs = 5
batch_size = 8
images_per_artist = 2
accumulation_steps = 4

backbone_lr = 0.000002
head_lr = 0.00001
projection_lr = 0.0001

num_workers = 2
seed = 42

if args.batch_size % args.images_per_artist != 0:
    parser.error("The batch size doesnt fit the images per artist")
if args.batch_size // args.images_per_artist < 2:
    parser.error("Need at least 2 different artists in a batch")
if args.images_per_artist < 2:
    parser.error("Need 2 paintings per artist for this loss")
if args.supcon_weight < 0 or args.temperature <= 0:
    parser.error("The loss weight or temperature is not valid")
if args.accumulation_steps < 1:
    parser.error("accumulation steps must be at least 1")

print("Starting the third training model")
print("Run name:", args.run_name)
print("Contrastive loss weight:", args.supcon_weight)
print("Using pytorch", torch.__version__)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if not torch.cuda.is_available():
    raise RuntimeError("Need to run this on the datalab GPU, its not found")
device = torch.device("cuda")
print("GPU found:", torch.cuda.get_device_name(0))

# float16 on the T4, if the GPU is newer we could use bfloat16
major, minor = torch.cuda.get_device_capability()
precision = torch.bfloat16 if major >= 8 and torch.cuda.is_bf16_supported() else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=(precision == torch.float16))
print("Mixed precision is", precision)

project = Path(__file__).resolve().parent.parent
cache = project / "data" / "raw" / "hf_cache"
cache.mkdir(parents=True, exist_ok=True)

print("Loading wikiart")
allData = load_dataset("huggan/wikiart", cache_dir=str(cache))["train"]
print("There are", len(allData), "paintings in total")
unknown = allData.features["artist"].str2int("Unknown Artist")
known = allData.filter(lambda a: a != unknown, input_columns=["artist"])
print("After removing unknown", len(known))

old_ids = sorted(set(known["artist"]))
names = []
artist_numbers = {}
for i, old in enumerate(old_ids):
    names.append(allData.features["artist"].int2str(old))
    artist_numbers[old] = i
n_artists = len(names)
print("Number of artists", n_artists)
print("First artists:", names[:5])

splitFile = project / "data" / "processed" / "split_indices.pt"
savedSplits = torch.load(splitFile, map_location="cpu", weights_only=True)
splits = {}
for name in ["train", "val", "test"]:
    splits[name] = torch.as_tensor(savedSplits[name], dtype=torch.long)
    print("Images for", name, len(splits[name]))

all_numbers = torch.cat([splits["train"], splits["val"], splits["test"]])
print("Checking the indices:", len(all_numbers), len(torch.unique(all_numbers)))
if len(all_numbers) != len(known) or len(torch.unique(all_numbers)) != len(known):
    raise ValueError("The train test split is not right")
if int(all_numbers.min()) < 0 or int(all_numbers.max()) >= len(known):
    raise ValueError("One index is outside the paintings data")

# all labels but using our new numbers 0 to 127
all_labels = np.array([artist_numbers[a] for a in known["artist"]], dtype=np.int64)


class MyPaintings(Dataset):
    def __init__(self, data, numbers, change_image):
        self.data = data
        self.numbers = numbers
        self.change_image = change_image

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        painting_id = int(self.numbers[i])
        row = self.data[painting_id]
        img = row["image"].convert("RGB")
        img = self.change_image(img)
        artist = artist_numbers[int(row["artist"])]
        return img, artist, painting_id


# the normal shuffle doesnt ensure 2 paintings from the same artist
# so this picks artists and then two paintings for each one
class MyBatchSampler(BatchSampler):
    def __init__(self, labels, batch_size, per_artist, seed):
        labels = np.asarray(labels, dtype=np.int64)
        self.how_many = per_artist
        self.artist_count = batch_size // per_artist
        self.batches = math.ceil(len(labels) / batch_size)
        self.seed = seed
        self.epoch = 0

        self.artists, amounts = np.unique(labels, return_counts=True)
        if len(self.artists) < self.artist_count:
            raise ValueError("Not enought artists")

        self.artist_places = {}
        for artist in self.artists:
            self.artist_places[int(artist)] = np.flatnonzero(labels == artist)
        for artist in self.artist_places:
            if len(self.artist_places[artist]) < self.how_many:
                raise ValueError("Not enough paintings for one artist")

        # bigger artists have a higher chance to be picked
        self.chances = amounts.astype(np.float64) / amounts.sum()

    def set_epoch(self, number):
        self.epoch = number

    def __len__(self):
        return self.batches

    def __iter__(self):
        random_generator = np.random.default_rng(self.seed + self.epoch)
        for step in range(self.batches):
            selected_artists = random_generator.choice(
                self.artists, size=self.artist_count, replace=False, p=self.chances
            )
            group = []
            for artist in selected_artists:
                some_paintings = random_generator.choice(
                    self.artist_places[int(artist)], size=self.how_many, replace=False
                )
                group.extend(some_paintings.tolist())
            random_generator.shuffle(group)
            yield group


# sme model as the fine tuning one but now also with a projector
model_name = "vit_base_patch16_dinov3.lvd1689m"

class AnotherArtistModel(nn.Module):
    def __init__(self, number_of_artists):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        size = self.backbone.num_features
        self.head = nn.Linear(size, number_of_artists)
        self.projector = nn.Sequential(
            nn.Linear(size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )

    def forward(self, pictures):
        features = self.backbone(pictures)
        guesses = self.head(features)
        other_features = self.projector(features)
        return guesses, other_features


def contrastive_loss(features, artist_labels, temperature):
    # we want paintings of the same artist to be closer to each other
    # and paintings from other artists should be further away so i decided for supvised contrastive learning 
    # this is the supervised contrastive loss

    # normalize the features first so we can compare them using cosine similarity
    features = F.normalize(features.float(), dim=-1)
    # calculate similarity between every painting and every other painting
    scores = (features @ features.T) / temperature
    # subtract the highest value for each row to not produe overflow later
    scores = scores - scores.max(dim=1, keepdim=True).values.detach()

    n = len(artist_labels)
    # we dont want to compare a painting with itself
    # find all pairs that belong to the same artis so remove the diagonal because these are the same paintings
    # transform similarities with exp, this is used for the probabilities in related arpproahces
    # the diagonal is multiplied with False (0) so it is excluded
    diagonal = torch.eye(n, device=features.device, dtype=torch.bool)
    same_artist = artist_labels[:, None].eq(artist_labels[None, :]) & ~diagonal
    other_positions = ~diagonal
    exponential = torch.exp(scores) * other_positions

    # calculate the log probability for each pair; high similarity means higher probability to be learned
    log_prob = scores - torch.log(
        exponential.sum(dim=1, keepdim=True).clamp_min(1e-12)
    )
    same_count = same_artist.sum(dim=1)
    can_use = same_count > 0
    # check if we have no mathing artists
    if not can_use.any():
        raise ValueError("Didnt find any same artist pairs")

    # calculate the loss for each painting - we only take the log probabilities of paintings from the same artist and take average of which we can use
    loss_each = -(log_prob * same_artist).sum(dim=1) / same_count.clamp_min(1)
    return loss_each[can_use].mean()


print("Preparing the DINO model")
model = AnotherArtistModel(n_artists)
old_checkpoint_path = project / "checkpoints" / "dinov3_finetuned_best.pt"
print("Loading previous fine tuned model from", old_checkpoint_path)
old_model = torch.load(old_checkpoint_path, map_location="cpu", weights_only=True)
if old_model.get("class_names") != names:
    raise ValueError("Artists do not match the old checkpoint")
if old_model.get("backbone") != model_name:
    raise ValueError("The backbone is different")

# old model did not have this projector so  weights are missing
loaded = model.load_state_dict(old_model["model_state"], strict=False)
if loaded.unexpected_keys or any(not name.startswith("projector.") for name in loaded.missing_keys):
    raise RuntimeError("Could not load the previous model correctly: " + str(loaded))
model = model.to(device)
print("Loaded old backbone and classifier, the new projector starts random")

imageSettings = timm.data.resolve_model_data_config(model.backbone)
change_image = timm.data.create_transform(**imageSettings, is_training=False)

training_data = MyPaintings(known, splits["train"], change_image)
validation_data = MyPaintings(known, splits["val"], change_image)
testing_data = MyPaintings(known, splits["test"], change_image)

train_artists = all_labels[splits["train"].numpy()]
batch_maker = MyBatchSampler(train_artists, args.batch_size, args.images_per_artist, args.seed)
trainloader = DataLoader(training_data, batch_sampler=batch_maker, num_workers=args.num_workers, pin_memory=True)
validloader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False,
                         num_workers=args.num_workers, pin_memory=True)
testloader = DataLoader(testing_data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
print("Training batches:", len(trainloader))
print("Validation batches:", len(validloader))
print("Test batches:", len(testloader))

# optimizer has diffrent learning rates for each part
opt = torch.optim.AdamW([
    {"params": model.backbone.parameters(), "lr": args.backbone_lr},
    {"params": model.head.parameters(), "lr": args.head_lr},
    {"params": model.projector.parameters(), "lr": args.projection_lr},
], weight_decay=0.01)
loss_func = nn.CrossEntropyLoss()
learning_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)


# evaluation proocedure, we calculate accuracy, top 5 accuracy and macro F1 score
# we all save and print it same as with the other files....could have been outsourced but it was more straight forward like this for now...
def check_model(loader, max_batches=None, save_predictions=False):
    model.eval()
    matrix = torch.zeros((n_artists, n_artists), dtype=torch.long)
    correct_top5 = 0
    total = 0
    all_probs = []
    all_targets = []
    all_indices = []

    for batch_i, (pictures, labels, numbers) in enumerate(loader):
        if max_batches is not None and batch_i >= max_batches:
            break
        pictures = pictures.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=precision):
            features = model.backbone(pictures)
            answers = model.head(features).float()
        predicted = answers.argmax(dim=1)
        five = answers.topk(5, dim=1).indices
        correct_top5 += int((five == labels[:, None]).any(dim=1).sum())
        total += len(labels)

        # counting everything to get F1 as well
        positions = (labels * n_artists + predicted).long()
        numbers2 = torch.bincount(positions, minlength=n_artists * n_artists)
        matrix += numbers2.reshape(n_artists, n_artists).cpu()

        if save_predictions:
            all_probs.append(answers.softmax(dim=1).cpu())
            all_targets.append(labels.cpu())
            all_indices.append(numbers.cpu())

    correct_each = matrix.diag().float()
    amount_per_artist = matrix.sum(1).float()
    guessed_per_artist = matrix.sum(0).float()
    f1_each = 2 * correct_each / (amount_per_artist + guessed_per_artist).clamp_min(1)
    scores = {
        "accuracy": float(correct_each.sum() / total),
        "top5_accuracy": correct_top5 / total,
        "macro_f1": float(f1_each.mean()),
    }
    if save_predictions:
        predictions = {
            "probabilities": torch.cat(all_probs),
            "labels": torch.cat(all_targets),
            "indices": torch.cat(all_indices),
        }
        return scores, predictions
    return scores


save_folder = project / "results" / args.run_name
model_folder = project / "checkpoints"
if not args.smoke_test:
    save_folder.mkdir(parents=True, exist_ok=True)
    model_folder.mkdir(parents=True, exist_ok=True)
    # save the settings so we know what we used
    (save_folder / "config.json").write_text(json.dumps(vars(args), indent=2))

checkpoint_file = model_folder / (args.run_name + "_best.pt")
best_f1 = -1
rows = []
all_epochs = 1 if args.smoke_test else args.epochs
print("Starting training for", all_epochs, "epoch(s)")

for epoch in range(1, all_epochs + 1):
    batch_maker.set_epoch(epoch)
    model.train()
    opt.zero_grad(set_to_none=True)
    sum_ce = 0
    sum_contrastive = 0
    seen = 0
    max_batches = min(len(trainloader), 2) if args.smoke_test else len(trainloader)

    for step, (pictures, labels, _) in enumerate(tqdm(trainloader, total=max_batches, desc=f"Epoch {epoch}/{all_epochs}")):
        if step >= max_batches:
            break
        pictures = pictures.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # update every 4 batches (or whatever we passed in the command)
        first_step = (step // args.accumulation_steps) * args.accumulation_steps
        group_size = min(args.accumulation_steps, max_batches - first_step)

        with torch.autocast("cuda", dtype=precision):
            answers, projected = model(pictures)
            current_ce = loss_func(answers, labels)
        if args.supcon_weight > 0:
            current_contrastive = contrastive_loss(projected, labels, args.temperature)
        else:
            current_contrastive = current_ce.new_zeros(())

        loss = (current_ce.float() + args.supcon_weight * current_contrastive) / group_size
        scaler.scale(loss).backward()
        sum_ce += current_ce.detach().item() * len(labels)
        sum_contrastive += current_contrastive.detach().item() * len(labels)
        seen += len(labels)

        if (step + 1) % args.accumulation_steps == 0 or step + 1 == max_batches:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

    val_scores = check_model(validloader, max_batches=1 if args.smoke_test else None)
    one_row = {
        "epoch": epoch,
        "train_ce": sum_ce / seen,
        "train_supcon": sum_contrastive / seen,
        "val_accuracy": val_scores["accuracy"],
        "val_top5": val_scores["top5_accuracy"],
        "val_macro_f1": val_scores["macro_f1"],
    }
    rows.append(one_row)
    print(json.dumps(one_row), flush=True)
    learning_schedule.step()

    if not args.smoke_test and val_scores["macro_f1"] > best_f1:
        best_f1 = val_scores["macro_f1"]
        torch.save({
            "model_state": model.state_dict(),
            "backbone": model_name,
            "class_names": names,
            "epoch": epoch,
            "val_metrics": val_scores,
            "supcon_weight": args.supcon_weight,
            "temperature": args.temperature,
            "seed": args.seed,
        }, checkpoint_file)
        print("Saved better model for epoch", epoch)

    if args.smoke_test:
        print("Smoke test done. No checkpoint saved.")
        raise SystemExit(0)

with (save_folder / "history.csv").open("w", newline="") as file:
    csvWriter = csv.DictWriter(file, fieldnames=rows[0].keys())
    csvWriter.writeheader()
    csvWriter.writerows(rows)

print("Load the best model for final testing")
best = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
model.load_state_dict(best["model_state"])
test_scores, test_predictions = check_model(testloader, save_predictions=True)

(save_folder / "test_metrics.json").write_text(json.dumps({"best_epoch": best["epoch"], **test_scores}, indent=2))
torch.save({**test_predictions, "class_names": names}, save_folder / "test_predictions.pt")
print("----- Final results -----")
print("Best epoch:", best["epoch"])
print("Test accuracy:", round(test_scores["accuracy"], 4))
print("Test top 5:", round(test_scores["top5_accuracy"], 4))
print("Test macro F1:", round(test_scores["macro_f1"], 4))
print("Saved checkpoint:", checkpoint_file)
print("All results:", save_folder)

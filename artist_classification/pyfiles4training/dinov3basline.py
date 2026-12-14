"""
Training file for the first artist classification model.

The pretrained DINOv3 frozen model is used as an inital test - so basically a simple classifier as baseline.
Instructions: install the libraries in teh requirements.txt and run the python file (same as the following python files in this folder)


"""

import random
from pathlib import Path
import timm
import torch
import pandas
import matplotlib
import plotly
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from datasets import load_dataset
from tqdm.auto import tqdm
from pathlib import Path


print("start with linear model")
print("Pytorch version ", torch.__version__)

# check if gpu is finally available in the datalab
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU found, this needs the gpu server")
# needs to be dynamic at some point i guess...
project = Path(__file__).resolve().parent.parent

# import from paintings into cache (see jupyter files to retrieve)
cache = project / "data" / "raw" / "hf_cache"
cache.mkdir(parents=True, exist_ok=True)
print("Loading wikiart...")
allData = load_dataset("huggan/wikiart", cache_dir=str(cache))["train"]
print("Number of images before filtering:", len(allData))

unknown_id = allData.features["artist"].str2int("Unknown Artist")
known = allData.filter(lambda x: x != unknown_id, input_columns=["artist"])
print("Length After removing unknown:", len(known))

#  resort because we removed one
old_ids = sorted(set(known["artist"]))
artist_numbers = {}
names = []
for i, old in enumerate(old_ids):
    artist_numbers[old] = i
    names.append(allData.features["artist"].int2str(old))

# check size and do some checkups
n_artists = len(names)
print("artists:", n_artists)
print("Some of them:", names[:8])
print("first label mapping:", list(artist_numbers.items())[:5])
if len(known) != 39530 or n_artists != 128:
    raise ValueError("The wikiart data does not have the same size as before")

# import indices from the notebook
split_path = project / "data" / "processed" / "split_indices.pt"
if not split_path.exists():
    raise FileNotFoundError(split_path)

# loads training, validation, and test splits
splitinfo = torch.load(split_path, map_location="cpu", weights_only=True)
splits = {}
for part in ["train", "val", "test"]:
    splits[part] = torch.as_tensor(splitinfo[part], dtype=torch.long)
    print(part, len(splits[part]))

# check for duplicates
all_numbers = torch.cat([splits["train"], splits["val"], splits["test"]])
print("Total number in the split file:", len(all_numbers))
print("Different indices:", len(torch.unique(all_numbers)))
if len(all_numbers) != len(known) or len(torch.unique(all_numbers)) != len(known):
    raise ValueError("Something is wrong with the train/test split")
if all_numbers.min() < 0 or all_numbers.max() >= len(known):
    raise ValueError("Wrong painting index in the split file")


class MyPaintings(Dataset):
    def __init__(self, data, numbers, change_image):
        self.data = data
        self.numbers = numbers
        self.change_image = change_image

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, i):
        image_number = int(self.numbers[i])
        row = self.data[image_number]
        picture = row["image"].convert("RGB")
        picture = self.change_image(picture)
        artist = artist_numbers[int(row["artist"])]
        return picture, artist


# store the features so can reuse them for the next DINOv3 applicaiton
feature_folder = project / "data" / "processed" / "features"
feature_folder.mkdir(parents=True, exist_ok=True)
feature_paths = {}
for name in ["train", "val", "test"]:
    feature_paths[name] = feature_folder / (name + ".pt")

need_features = []
for part in ["train", "val", "test"]:
    file = feature_paths[part]
    if file.exists():
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if "indices" in saved and torch.equal(saved["indices"], splits[part]):
            print("Already have features for", part)
            continue
    need_features.append(part)
    print("Missing features:", part)

# only load the large model if some features are missing
if len(need_features) != 0:
    model_name = "vit_base_patch16_dinov3.lvd1689m"
    print("Loading DINOv3 now")
    backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
    backbone = backbone.to(device)
    backbone.eval()

    settings = timm.data.resolve_model_data_config(backbone)
    transform = timm.data.create_transform(**settings, is_training=False)
    print("Feature count from the network:", backbone.num_features)

    # calculate all the representations
    with torch.inference_mode():
        for part in need_features:
            paintings = MyPaintings(known, splits[part], transform)
            loader = DataLoader(
                paintings, batch_size=16, shuffle=False,
                num_workers=2, pin_memory=True
            )
            feature_list = []
            label_list = []
            batches = 0
            print("Processing", part)

            for pictures, labels in tqdm(loader, desc=part):
                pictures = pictures.to(device, non_blocking=True)
                features = backbone(pictures)
                feature_list.append(features.float().cpu())
                label_list.append(labels.cpu())
                batches += 1

            x = torch.cat(feature_list)
            y = torch.cat(label_list)
            print("Done with", batches, "batches")
            print(part, "feature shape:", x.shape)
            print("Labels:", y.shape, "first ones:", y[:5].tolist())

            torch.save({"features": x, "labels": y, "indices": splits[part]}, feature_paths[part])
            print("Saved to", feature_paths[part])

    del backbone
    torch.cuda.empty_cache()
else:
    print("All saved features are there")

print("load the training features")
train_file = torch.load(feature_paths["train"], map_location="cpu", weights_only=True)
trainX = train_file["features"]
trainY = train_file["labels"]

val_file = torch.load(feature_paths["val"], map_location="cpu", weights_only=True)
val_x = val_file["features"].to(device)
val_y = val_file["labels"].to(device)

test_file = torch.load(feature_paths["test"], map_location="cpu", weights_only=True)
test_x = test_file["features"].to(device)
test_y = test_file["labels"].to(device)

print("Train:", trainX.shape, "Validation:", val_x.shape)
print("Test:", test_x.shape)
print("Artists in training data:", int(trainY.min()), "to", int(trainY.max()))
print("Are all the feature dimensions equal?", trainX.shape[1] == val_x.shape[1] == test_x.shape[1])

# train only with single layer as first start 
number_of_inputs = trainX.shape[1]
net = nn.Linear(number_of_inputs, n_artists).to(device)
print("Trainable parameters:", sum(p.numel() for p in net.parameters()))

trainloader = DataLoader(TensorDataset(trainX, trainY), batch_size=512, shuffle=True)
loss_func = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)


def check_model(features, correct_labels):
    net.eval()
    results = net(features)
    guess = results.argmax(dim=1)
    accuracy = (guess == correct_labels).float().mean().item()

    five = results.topk(5, dim=1).indices
    top5 = (five == correct_labels[:, None]).any(dim=1).float().mean().item()

    # f1 for each artist and then their average
    positions = correct_labels * n_artists + guess
    counts = torch.bincount(positions, minlength=n_artists * n_artists)
    matrix = counts.reshape(n_artists, n_artists)
    true_correct = matrix.diag().float()
    actual = matrix.sum(1).float()
    predicted = matrix.sum(0).float()
    artist_f1 = 2 * true_correct / (actual + predicted).clamp_min(1)
    f1 = artist_f1.mean().item()
    return accuracy, top5, f1


# save the headweights
save_folder = project / "checkpoints"
save_folder.mkdir(parents=True, exist_ok=True)
model_file = save_folder / "linear_probe_best.pt"

best_f1 = -1
print("Starting the training, 30 epochs")
for epoch in range(1, 31):
    net.train()
    sum_loss = 0

    for bx, by in trainloader:
        bx = bx.to(device)
        by = by.to(device)
        opt.zero_grad(set_to_none=True)
        answer = net(bx)
        current_loss = loss_func(answer, by)
        current_loss.backward()
        opt.step()
        sum_loss += current_loss.item() * len(by)

    average_loss = sum_loss / len(trainY)
    acc, top_five, f1 = check_model(val_x, val_y)
    print("Epoch", epoch, "loss", round(average_loss, 4), "validation", round(acc, 4))
    print("  Top 5:", round(top_five, 4), "F1:", round(f1, 4))

    if f1 > best_f1:
        best_f1 = f1
        # needs to have these names in the checkpoint for train_finetune.py
        torch.save({
            "model_state": net.state_dict(),
            "class_names": names,
            "backbone": "vit_base_patch16_dinov3.lvd1689m",
            "epoch": epoch,
            "val_f1": f1,
        }, model_file)
        print("Saved better model!")

print("Finished training. Testing the best version")
best = torch.load(model_file, map_location="cpu", weights_only=True)
net.load_state_dict(best["model_state"])
test_accuracy, test_top5, test_f1 = check_model(test_x, test_y)
print("Best epoch:", best["epoch"])
print("Test accuracy:", round(test_accuracy, 4))
print("Test top-5:", round(test_top5, 4))
print("Test macro F1:", round(test_f1, 4))
print("Saved at", model_file)

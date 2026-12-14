"""
One more experiemnt for the artist classifiction:  the artist batches are specifically picked by color palette and pick from the same genre in the metadata if possible (can be swtiched of for experimentation)
So I first looked at the miscalssified pictures and similarities in the color profiles. so focusing the contrastive learning and learning color dfifferences as pairwise batches seems reasonable.
However, there might be much more to it. For exmaple, the brush strokes or the placement of the objects would be so instresting to consider...I honestly needed to limit the time working on this as this onl ya 3 ECTS course...

Paraemters same as before: --supcon-weight 0.05
Run only with color (no genre): --run-name m3_palette_only --disable-genre-conditioning --supcon-weight 0.05

To check the sampling before training for inital eval: --audit-only
"""
from tqdm.auto import tqdm
from PIL import Image
import math
import json
import csv
import random
import argparse
from pathlib import Path
import torch
import numpy as np
import timm
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from datasets import load_dataset
from pathlib import Path


# same batch setup as before, 2 paintings for every artist
class ArtistBatchSampler(BatchSampler):
    def __init__(self, labels, batch_size, images_per_artist, seed):
        labels = np.asarray(labels, dtype=np.int64)
        self.k = images_per_artist
        self.p = batch_size // images_per_artist
        self.steps = math.ceil(len(labels) / batch_size)
        self.seed = seed
        self.epoch = 0
        self.classes, counts = np.unique(labels, return_counts=True)
        if len(self.classes) < self.p:
            raise ValueError("Not enough different artists for a batch")
        self.positions = {}
        for artist in self.classes:
            self.positions[int(artist)] = np.flatnonzero(labels == artist)
        if any(len(x) < self.k for x in self.positions.values()):
            raise ValueError("Not enough images of one of the artists")
        # artists with more paintings also have a higher chance here
        self.probs = counts.astype(np.float64) / counts.sum()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for i in range(self.steps):
            artists = rng.choice(self.classes, size=self.p, replace=False, p=self.probs)
            imgs = []
            for artist in artists:
                some = rng.choice(self.positions[int(artist)], size=self.k, replace=False)
                imgs.extend(some.tolist())
            rng.shuffle(imgs)
            yield imgs


# palette histogram for hue / saturation / value.
# we use a rather small image here, since we just need the color distribution
# it doesnt take into account WHERE a color is in the painting
# this is also not really the same as an actual painters color technique... i guess this could be improved much more but honestly this is quite much work for 3 ECTS.  would have loved to spend more time on this esspecially....

def palette_descriptor(picture):
    little_img = picture.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    hsv_img = little_img.convert("HSV")
    values = np.asarray(hsv_img, dtype=np.int32)
    h = values[:, :, 0] * 12 // 256
    s = values[:, :, 1] * 4 // 256
    v = values[:, :, 2] * 4 // 256
    all_bins = ((h * 4 + s) * 4 + v).ravel()
    histogram = np.bincount(all_bins, minlength=192).astype(np.float32)
    histogram = histogram / max(histogram.sum(), 1.0)
    return np.sqrt(histogram)


def load_or_create_train_palettes(known_data, train_indices):
    project = Path(__file__).resolve().parent.parent
    palette_file = project / "data" / "processed" / "palette_hsv_12_4_4_64_v1_train.pt"
    train_indices = torch.as_tensor(train_indices, dtype=torch.long).cpu()

    # no point calculating the 31k palettes again if we allready have them
    if palette_file.exists():
        old = torch.load(palette_file, map_location="cpu", weights_only=True)
        if (old.get("version") == "hsv_12_4_4_64_v1"
                and torch.equal(old["indices"], train_indices)
                and old["features"].shape == (len(train_indices), 192)):
            print("Found the saved palette file", palette_file)
            return old["features"].numpy()
        print("Saved palettes dont seem to fit, calculating again")

    print("Getting the color palettes, this is only done on train paintings")
    things = []
    for painting_idx in tqdm(train_indices, desc="Training palettes"):
        img = known_data[int(painting_idx)]["image"]
        things.append(palette_descriptor(img))
    palettes = np.stack(things).astype(np.float32)
    palette_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": "hsv_12_4_4_64_v1",
        "indices": train_indices,
        "features": torch.from_numpy(palettes),
    }, palette_file)
    print("Saved", len(palettes), "palettes to", palette_file)
    return palettes


# this is the new part of the experiment
# we still have 4 artists, 2 images each, just picking OTHER artists differently one painting is the anchor, and we try to find similar colors from other artists
# the selected negative must be a different artist, but preferably same genre so basically en extension from the constrative learning with special sampling 
class GenrePaletteArtistBatchSampler(ArtistBatchSampler):
    def __init__(self, mapped_train_labels, palette_features, genre_labels,
                 batch_size, images_per_artist, seed, probability,
                 candidate_pool, semi_hard_lower, semi_hard_upper,
                 condition_on_genre=True):
        super().__init__(mapped_train_labels, batch_size, images_per_artist, seed)
        self.labels = np.asarray(mapped_train_labels, dtype=np.int64)
        self.features = np.asarray(palette_features, dtype=np.float32)
        self.genres = np.asarray(genre_labels, dtype=np.int64)
        if len(self.features) != len(self.labels) or self.genres.shape != self.labels.shape:
            raise ValueError("The palette / metadata doesnt match the data")

        self.probability = probability
        self.candidate_pool = candidate_pool
        self.semi_hard_lower = semi_hard_lower
        self.semi_hard_upper = semi_hard_upper
        self.condition_on_genre = bool(condition_on_genre)
        self.all_positions = np.arange(len(self.labels), dtype=np.int64)
        self.genre_positions = {}
        for genre in np.unique(self.genres):
            if genre >= 0:
                self.genre_positions[int(genre)] = np.flatnonzero(self.genres == genre)

    def draw_anchor(self, rng):
        artist = int(rng.choice(self.classes, p=self.probs))
        return rng.choice(self.positions[artist], size=self.k, replace=False)

    # returns the batch and some extra details. The notebook needs these
    # for showing us the selected paintings, scores and genre and such
    def sample_with_details(self, rng, anchor_positions=None, mode=None):
        if mode is None:
            mode = "genre_palette" if self.condition_on_genre else "palette"
        if mode not in ("random", "palette", "genre_palette"):
            raise ValueError("Unknown sampling mode " + str(mode))

        if anchor_positions is None:
            anchor_positions = self.draw_anchor(rng)
        anchor_positions = np.asarray(anchor_positions, dtype=np.int64)
        if len(anchor_positions) != self.k:
            raise ValueError("Wrong number of paintings for the anchor")
        first_painting = int(anchor_positions[0])
        first_artist = int(self.labels[first_painting])
        first_genre = int(self.genres[first_painting])
        if np.any(self.labels[anchor_positions] != first_artist):
            raise ValueError("The anchor paintings arent the same artist")
        if len(set(anchor_positions.tolist())) != self.k:
            raise ValueError("The anchor paintings should be different images")

        batch = list(map(int, anchor_positions))
        already_artists = {first_artist}
        negatives = []
        anchor_colors = self.features[first_painting]

        def add_other_painting(position, source):
            position = int(position)
            artist = int(self.labels[position])
            if artist in already_artists:
                return False
            possible = self.positions[artist]
            possible = possible[possible != position]
            if len(possible) < self.k - 1:
                return False
            companions = [int(p) for p in rng.choice(possible, self.k - 1, replace=False)]
            already_artists.add(artist)
            batch.append(position)
            batch.extend(companions)
            negatives.append({
                "position": position,
                "companions": companions,
                "artist": artist,
                "genre": int(self.genres[position]),
                "genre_match": bool(self.genres[position] == first_genre and first_genre >= 0),
                "overlap": float(self.features[position] @ anchor_colors),
                "selection": source,
            })
            return True

        # first get candidates and calculate their histogram similarity
        # we dont take the most similar 1% as these might be some weird matches
        # then pick within the top 20%, but not always the absolute top match
        def select_palette_matches(pool, source):
            if len(already_artists) >= self.p or len(pool) == 0:
                return
            size = min(self.candidate_pool, len(pool))
            candidates = rng.choice(pool, size=size, replace=False)
            candidates = candidates[~np.isin(self.labels[candidates], list(already_artists))]
            if not len(candidates):
                return
            similarities = self.features[candidates] @ anchor_colors
            ordered = candidates[np.argsort(similarities)[::-1]]
            lower = int(len(ordered) * self.semi_hard_lower)
            upper = max(lower + 1, int(len(ordered) * self.semi_hard_upper))

            # first try the more similar ones, later the rest if artists are missing
            for section, description in (
                (ordered[lower:upper], "semi-hard band"),
                (ordered[upper:], "broader palette band"),
            ):
                for position in rng.permutation(section):
                    if add_other_painting(position, source + ": " + description):
                        if len(already_artists) >= self.p:
                            return

        if mode == "random":
            options = np.array([x for x in self.classes if int(x) != first_artist])
            chances = np.array([self.probs[np.searchsorted(self.classes, x)] for x in options])
            artists = rng.choice(options, size=self.p - 1, replace=False, p=chances / chances.sum())
            for artist in artists:
                position = int(rng.choice(self.positions[int(artist)]))
                add_other_painting(position, "random")
        else:
            if mode == "genre_palette" and first_genre in self.genre_positions:
                select_palette_matches(self.genre_positions[first_genre], "same genre")
            # genre does not always have enough other artists, so fallback to all
            select_palette_matches(self.all_positions, "all genres")
            if len(already_artists) < self.p:
                options = np.array([x for x in self.classes if int(x) not in already_artists])
                chances = np.array([self.probs[np.searchsorted(self.classes, x)] for x in options])
                artists = rng.choice(options, size=self.p - len(already_artists),
                                     replace=False, p=chances / chances.sum())
                for artist in artists:
                    position = int(rng.choice(self.positions[int(artist)]))
                    add_other_painting(position, "random fallback")

        if len(batch) != self.p * self.k or len(negatives) != self.p - 1:
            raise RuntimeError("Something is wrong with the selected batch")
        details = {
            "mode": mode,
            "anchor_position": first_painting,
            "anchor_positive_positions": [int(x) for x in anchor_positions[1:]],
            "anchor_artist": first_artist,
            "anchor_genre": first_genre,
            "negatives": negatives,
            "batch_positions": batch,
        }
        return batch, details

    def __iter__(self):
        if self.probability == 0:
            yield from ArtistBatchSampler.__iter__(self)
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        for i in range(self.steps):
            if rng.random() < self.probability:
                group, _ = self.sample_with_details(rng)
            else:
                # sometimes we just pick random groups so its not ALL palette based
                artists = rng.choice(self.classes, size=self.p, replace=False, p=self.probs)
                group = []
                for artist in artists:
                    group.extend(rng.choice(self.positions[int(artist)],
                                            size=self.k, replace=False).tolist())
            rng.shuffle(group)
            yield group


def metadata_sampler_audit(labels, palettes, genres, args, n_anchors=200):
    # use the same anchor paintings for the three ways of picking negatives for comparatibiliy
    sampler = GenrePaletteArtistBatchSampler(
        labels, palettes, genres, args.batch_size, args.images_per_artist,
        args.seed, 1.0, args.candidate_pool,
        args.semi_hard_lower, args.semi_hard_upper,
    )
    rng = np.random.default_rng(args.seed + 9127)
    anchors = []
    for i in range(n_anchors):
        anchors.append(sampler.draw_anchor(rng))

    stats = {}
    for number, mode in enumerate(["random", "palette", "genre_palette"]):
        selection_rng = np.random.default_rng(args.seed + 20000 + number)
        overlaps = []
        genre_same = []
        all_pairs = []
        for anchor in anchors:
            group, detail = sampler.sample_with_details(selection_rng, anchor, mode=mode)
            for neg in detail["negatives"]:
                overlaps.append(neg["overlap"])
                genre_same.append(neg["genre_match"])
            group = np.asarray(group)
            similarity = palettes[group] @ palettes[group].T
            # use upper triangle so every pair is counted once
            mask = np.triu(labels[group, None] != labels[None, group], k=1)
            all_pairs.extend(similarity[mask].tolist())
        stats[mode] = {
            "mean_anchor_selected_negative_overlap": round(float(np.mean(overlaps)), 4),
            "same_genre_fraction_of_selected_negatives": round(float(np.mean(genre_same)), 4),
            "cross_artist_all_pairs_overlap": round(float(np.mean(all_pairs)), 4),
        }
    print("Comparing sampling with", n_anchors, "anchors")
    print(json.dumps(stats, indent=2))
    if stats["genre_palette"]["same_genre_fraction_of_selected_negatives"] <= stats["palette"]["same_genre_fraction_of_selected_negatives"]:
        print("Genre did not improve matching in this audit? check the data")
    return stats


class MyPaintings(Dataset):
    def __init__(self, data, indices, label_map, transform):
        self.data = data
        self.indices = torch.as_tensor(indices, dtype=torch.long)
        self.artist_map = label_map
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image_id = int(self.indices[i])
        row = self.data[image_id]
        image = row["image"].convert("RGB")
        return self.transform(image), self.artist_map[int(row["artist"])], image_id


def load_data():
    project = Path.cwd()
    project = project.parent
    folder = project / "data" / "raw" / "hf_cache"
    folder.mkdir(parents=True, exist_ok=True)
    print("Loading wikiart")
    data = load_dataset("huggan/wikiart", cache_dir=str(folder))["train"]
    unknown = data.features["artist"].str2int("Unknown Artist")
    known = data.filter(lambda x: x != unknown, input_columns=["artist"])
    print("Images before and after removing unknown:", len(data), len(known))
    old_artist_ids = sorted(set(known["artist"]))
    names = []
    remap = {}
    for i, old_id in enumerate(old_artist_ids):
        names.append(data.features["artist"].int2str(old_id))
        remap[old_id] = i
    print("Artists:", len(names))

    file = project / "data" / "processed" / "split_indices.pt"
    info = torch.load(file, map_location="cpu", weights_only=True)
    splits = {}
    for name in ["train", "val", "test"]:
        splits[name] = torch.as_tensor(info[name], dtype=torch.long)
        print("Split", name, len(splits[name]))
    all_ind = torch.cat([splits["train"], splits["val"], splits["test"]])
    if len(all_ind) != len(known) or len(torch.unique(all_ind)) != len(known):
        raise RuntimeError("The split file doesnt match the images")
    if int(all_ind.min()) < 0 or int(all_ind.max()) >= len(known):
        raise RuntimeError("Wrong index in the split file")

    labels = np.array([remap[x] for x in known["artist"]], dtype=np.int64)
    print("Some labels", labels[:10])
    return known, names, remap, labels, splits


class ArtModel(nn.Module):
    def __init__(self, artist_count):
        super().__init__()
        model_name = "vit_base_patch16_dinov3.lvd1689m"
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        size = self.backbone.num_features
        self.head = nn.Linear(size, artist_count)
        # the added projection for the contrastive loss, same as the other model
        self.projector = nn.Sequential(nn.Linear(size, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))

    def forward(self, images):
        features = self.backbone(images)
        return self.head(features), self.projector(features)


def contrastive_loss(features, artist_labels, temperature):
    # we want other paintings by same artist more similar than other artists
    # to do this compare each image with every other image in the batch
    features = F.normalize(features.float(), dim=-1)
    scores = (features @ features.T) / temperature
    # subtract max so exponentials dont go too big
    scores = scores - scores.max(dim=1, keepdim=True).values.detach()
    n = len(artist_labels)
    diagonal = torch.eye(n, device=features.device, dtype=torch.bool)
    same_artist = artist_labels[:, None].eq(artist_labels[None, :]) & ~diagonal
    other_positions = ~diagonal
    exponential = torch.exp(scores) * other_positions
    log_prob = scores - torch.log(exponential.sum(dim=1, keepdim=True).clamp_min(1e-12))
    same_count = same_artist.sum(dim=1)
    can_use = same_count > 0
    if not can_use.any():
        raise ValueError("No same artist pairs in this batch")
    # only the same artist goes in numerator, but all others in denominator; average positive pairs so artists with more dont get more weight
    loss_each = -(log_prob * same_artist).sum(dim=1) / same_count.clamp_min(1)
    return loss_each[can_use].mean()


def check_model(model, loader, device, precision, n_artists, max_batches=None, predictions=False):
    model.eval()
    counts = torch.zeros((n_artists, n_artists), dtype=torch.long)
    five_correct = 0
    total = 0
    all_probs, all_y, all_numbers = [], [], []
    with torch.inference_mode():
        for batch_number, (pictures, labels, indices) in enumerate(loader):
            if max_batches is not None and batch_number >= max_batches:
                break
            pictures = pictures.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=precision):
                features = model.backbone(pictures)
                output = model.head(features).float()
            guess = output.argmax(dim=1)
            top_five = output.topk(5, dim=1).indices
            five_correct += int((top_five == labels[:, None]).any(dim=1).sum())
            total += len(labels)
            ids = (labels * n_artists + guess).long()
            counts += torch.bincount(ids, minlength=n_artists * n_artists).reshape(n_artists, n_artists).cpu()
            if predictions:
                all_probs.append(output.softmax(dim=1).cpu())
                all_y.append(labels.cpu())
                all_numbers.append(indices.cpu())

    correct = counts.diag().float()
    real_amount = counts.sum(1).float()
    predicted_amount = counts.sum(0).float()
    result = {
        "accuracy": float(correct.sum() / total),
        "top5_accuracy": five_correct / total,
        "macro_f1": float((2 * correct / (real_amount + predicted_amount).clamp_min(1)).mean()),
    }
    if predictions:
        return result, {
            "probabilities": torch.cat(all_probs),
            "labels": torch.cat(all_y),
            "indices": torch.cat(all_numbers),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="m3_genre_palette")
    parser.add_argument("--supcon-weight", type=float, default=0.05)
    parser.add_argument("--disable-genre-conditioning", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--palette-probability", type=float, default=0.75)
    args = parser.parse_args()
    if args.supcon_weight < 0 or not 0 <= args.palette_probability <= 1:
        parser.error("Invalid weight or palette probability")
    if args.audit_only and args.smoke_test:
        parser.error("Choose audit-only or smoke-test")

    print("Starting palette and genre experiment", args.run_name)
    print("Pytorch", torch.__version__)
    args.seed = 42
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    known, names, artist_map, all_labels, splits = load_data()
    n_artists = len(names)
    print("Number of paintings / artists:", len(known), n_artists)
    train_labels = all_labels[splits["train"].numpy()]
    palettes = load_or_create_train_palettes(known, splits["train"])
    if "genre" not in known.features or "style" not in known.features:
        raise KeyError("WikiArt needs genre and style here")
    genres = np.asarray(known["genre"], dtype=np.int64)
    train_genres = genres[splits["train"].numpy()]
    print("Different genres in train:", len(np.unique(train_genres)))

    # same settings as before to compare thigs
    args.batch_size = 8
    args.images_per_artist = 2
    args.candidate_pool = 512
    args.semi_hard_lower = 0.01
    args.semi_hard_upper = 0.20
    metadata_sampler_audit(train_labels, palettes, train_genres, args)
    if args.audit_only:
        print("Done, this was only the sampler check. No training")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU available, use the datalab GPU")
    device = torch.device("cuda")
    print("Running on", torch.cuda.get_device_name(0))
    major, minor = torch.cuda.get_device_capability()
    precision = torch.bfloat16 if major >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == torch.float16))
    print("Precision", precision)
    if args.disable_genre_conditioning:
        print("Training only with palettes, ignoring genres")
    else:
        print("Training with genre + palette negatives")

    project = Path(__file__).resolve().parent.parent
    model_name = "vit_base_patch16_dinov3.lvd1689m"
    saved = torch.load(project / "checkpoints" / "dinov3_finetuned_best.pt",
                       map_location="cpu", weights_only=True)
    if saved.get("class_names") != names or saved.get("backbone") != model_name:
        raise ValueError("The old model checkpoint doesnt match the artists or backbone")

    model = ArtModel(n_artists)
    status = model.load_state_dict(saved["model_state"], strict=False)
    if status.unexpected_keys or any(not key.startswith("projector.") for key in status.missing_keys):
        raise RuntimeError("Problem with loading the B2 model: " + str(status))
    model = model.to(device)
    print("Loaded the fine tuned network, projection is new")

    settings = timm.data.resolve_model_data_config(model.backbone)
    transform = timm.data.create_transform(**settings, is_training=False)
    train_data = MyPaintings(known, splits["train"], artist_map, transform)
    validation_data = MyPaintings(known, splits["val"], artist_map, transform)
    test_data = MyPaintings(known, splits["test"], artist_map, transform)

    sampler = GenrePaletteArtistBatchSampler(
        train_labels, palettes, train_genres,
        args.batch_size, args.images_per_artist, args.seed,
        args.palette_probability, args.candidate_pool,
        args.semi_hard_lower, args.semi_hard_upper,
        condition_on_genre=not args.disable_genre_conditioning,
    )
    number_of_workers = 2
    trainloader = DataLoader(train_data, batch_sampler=sampler, num_workers=number_of_workers, pin_memory=True)
    valloader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False,
                           num_workers=number_of_workers, pin_memory=True)
    testloader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=number_of_workers, pin_memory=True)
    print("Train batches:", len(trainloader))
    print("Validation images:", len(validation_data))

    backbone_lr = 0.000002
    head_lr = 0.00001
    projector_lr = 0.0001
    accumulate = 4
    epochs = 5
    temp = 0.1
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": backbone_lr},
        {"params": model.head.parameters(), "lr": head_lr},
        {"params": model.projector.parameters(), "lr": projector_lr},
    ], weight_decay=0.01)
    loss_function = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    result_folder = project / "results" / args.run_name
    model_folder = project / "checkpoints"
    # smoke test shouldnt overwrite real results
    if not args.smoke_test:
        result_folder.mkdir(parents=True, exist_ok=True)
        model_folder.mkdir(parents=True, exist_ok=True)
        # same output format as the previous scripts
        config = {
            "run_name": args.run_name, "supcon_weight": args.supcon_weight,
            "temperature": temp, "epochs": epochs, "batch_size": args.batch_size,
            "images_per_artist": args.images_per_artist, "accumulation_steps": accumulate,
            "backbone_lr": backbone_lr, "head_lr": head_lr,
            "projection_lr": projector_lr, "num_workers": number_of_workers,
            "seed": args.seed, "palette_probability": args.palette_probability,
            "candidate_pool": args.candidate_pool, "semi_hard_lower": args.semi_hard_lower,
            "semi_hard_upper": args.semi_hard_upper,
            "disable_genre_conditioning": args.disable_genre_conditioning,
            "smoke_test": args.smoke_test, "audit_only": args.audit_only,
        }
        (result_folder / "config.json").write_text(json.dumps(config, indent=2))

    best_file = model_folder / (args.run_name + "_best.pt")
    best_f1 = -1.0
    history = []
    amount_epochs = 1 if args.smoke_test else epochs

    for epoch in range(1, amount_epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        sum_ce = 0.0
        sum_supcon = 0.0
        seen = 0.0
        actual_batches = min(2, len(trainloader)) if args.smoke_test else len(trainloader)

        for batch_no, (images, labels, _) in enumerate(tqdm(trainloader,
                                    total=actual_batches, desc=f"Epoch {epoch}/{amount_epochs}")):
            if batch_no >= actual_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            # last group can be shorter, so divide by its actual size
            group_start = (batch_no // accumulate) * accumulate
            group_size = min(accumulate, actual_batches - group_start)
            with torch.autocast("cuda", dtype=precision):
                output, z = model(images)
                ce = loss_function(output, labels)
            sc = contrastive_loss(z, labels, temp) if args.supcon_weight > 0 else ce.new_zeros(())
            loss = (ce.float() + args.supcon_weight * sc) / group_size
            scaler.scale(loss).backward()
            sum_ce += ce.detach().item() * len(labels)
            sum_supcon += sc.detach().item() * len(labels)
            seen += len(labels)
            if (batch_no + 1) % accumulate == 0 or batch_no + 1 == actual_batches:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

        val_scores = check_model(model, valloader, device, precision, n_artists,
                                 max_batches=1 if args.smoke_test else None)
        row = {
            "epoch": epoch,
            "train_ce": sum_ce / seen,
            "train_supcon": sum_supcon / seen,
            "val_accuracy": val_scores["accuracy"],
            "val_top5": val_scores["top5_accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        scheduler.step()
        if not args.smoke_test and val_scores["macro_f1"] > best_f1:
            best_f1 = val_scores["macro_f1"]
            torch.save({
                "model_state": model.state_dict(),
                "backbone": model_name,
                "class_names": names,
                "epoch": epoch,
                "val_metrics": val_scores,
                "supcon_weight": args.supcon_weight,
                "temperature": temp,
                "seed": args.seed,
            }, best_file)
            print("Saved new best model at epoch", epoch)
        if args.smoke_test:
            print("The quick test worked, no model saved")
            return

    with (result_folder / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    best = torch.load(best_file, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"])
    test_result, predictions = check_model(model, testloader, device, precision, n_artists,
                                           predictions=True)
    (result_folder / "test_metrics.json").write_text(json.dumps({
        "best_epoch": best["epoch"], **test_result,
    }, indent=2))
    torch.save({**predictions, "class_names": names}, result_folder / "test_predictions.pt")

    print("Finished training")
    print("Best epoch", best["epoch"])
    print("Test accuracy:", round(test_result["accuracy"], 4))
    print("Test top 5:", round(test_result["top5_accuracy"], 4))
    print("Test macro F1:", round(test_result["macro_f1"], 4))
    print("Model saved at", best_file)


if __name__ == "__main__":
    main()

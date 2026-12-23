import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from torchvision import datasets, transforms
from sklearn.utils import shuffle
from torch.utils.data import Dataset
from PIL import Image


def _safe_load(path):
    try:
        return torch.load(path, weights_only=True)
    except TypeError:
        return torch.load(path)


tiny_dir = "./data/tiny-imagenet-200"
file_dir = "./data/binary_tinyimagenet25"


class TinyINValDataset(Dataset):

    def __init__(self, images_dir, ann_path, class_to_idx, transform=None):
        self.images_dir = images_dir
        self.transform = transform
        self.class_to_idx = class_to_idx
        self.samples = []
        if not os.path.isfile(ann_path):
            raise FileNotFoundError(f"val annotations not found: {ann_path}")
        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    parts = line.strip().split()
                if len(parts) < 2:
                    continue
                (fname, wnid) = (parts[0], parts[1])
                if wnid not in self.class_to_idx:
                    continue
                path = os.path.join(images_dir, fname)
                if not os.path.isfile(path):
                    continue
                target = self.class_to_idx[wnid]
                self.samples.append((path, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        (path, target) = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return (img, target)


def _all_bins_exist(dir_path, n_tasks=25):
    for t in range(n_tasks):
        for s in ["train", "test"]:
            for a in ["x", "y"]:
                p = os.path.join(dir_path, f"data{t}{s}{a}.bin")
                if not os.path.exists(p):
                    return False
    return True


def _build_label_to_task(tasks, n_classes=200):
    label2task = np.full(n_classes, -1, dtype=int)
    label2local = np.full(n_classes, -1, dtype=int)
    for t, cls_list in enumerate(tasks):
        for local_idx, c in enumerate(list(cls_list)):
            label2task[c] = t
            label2local[c] = local_idx
    return (label2task, label2local)


def get(seed=0, pc_valid=0.1):
    data = {}
    taskcla = []
    size = [3, 64, 64]
    need_build = True
    if os.path.isdir(file_dir) and _all_bins_exist(file_dir, n_tasks=25):
        need_build = False
    if need_build:
        if not Path(tiny_dir).is_dir():
            with TemporaryDirectory(dir="data") as temp:
                with ZipFile("data/tiny-imagenet-200.zip") as archive:
                    archive.extractall(temp)
                (Path(temp) / "tiny-imagenet-200").rename(tiny_dir)
        os.makedirs(file_dir, exist_ok=True)
        mean = [0.4802, 0.4481, 0.3975]
        std = [0.277, 0.2691, 0.2821]
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        dat = {}
        dat["train"] = datasets.ImageFolder(os.path.join(tiny_dir, "train"), transform=transform)
        val_images_dir = os.path.join(tiny_dir, "val", "images")
        val_ann_path = os.path.join(tiny_dir, "val", "val_annotations.txt")
        dat["val"] = TinyINValDataset(
            val_images_dir, val_ann_path, dat["train"].class_to_idx, transform=transform
        )
        # The labeled validation images form the test split.
        classes = list(range(200))
        classes = shuffle(classes, random_state=seed)
        tasks = [classes[i * 8 : (i + 1) * 8] for i in range(25)]
        (label2task, label2local) = _build_label_to_task(tasks, n_classes=200)
        for t in range(25):
            data[t] = {
                "name": "tinyimagenet",
                "ncla": 8,
                "train": {"x": [], "y": []},
                "test": {"x": [], "y": []},
            }
        for s in ["train", "val"]:
            loader = torch.utils.data.DataLoader(dat[s], batch_size=1, shuffle=False, num_workers=0)
            for image, target in loader:
                c = int(target.item())
                t = int(label2task[c])
                y_local = int(label2local[c])
                bucket = "train" if s == "train" else "test"
                data[t][bucket]["x"].append(image)
                data[t][bucket]["y"].append(y_local)
        for t in range(25):
            for s in ["train", "test"]:
                xs = data[t][s]["x"]
                ys = data[t][s]["y"]
                if len(xs) == 0:
                    x_tensor = torch.empty((0, *size))
                    y_tensor = torch.empty((0,), dtype=torch.long)
                else:
                    x_tensor = torch.cat(xs, dim=0).view(-1, *size)
                    y_tensor = torch.tensor(np.array(ys, dtype=np.int64), dtype=torch.long).view(-1)
                torch.save(x_tensor, os.path.join(file_dir, f"data{t}{s}x.bin"))
                torch.save(y_tensor, os.path.join(file_dir, f"data{t}{s}y.bin"))
    print(f"Loading Tiny-ImageNet 25-split binaries from: {file_dir}")
    data = {}
    ids = list(np.arange(25))
    print("Task order =", ids)
    for i in range(25):
        data[i] = dict.fromkeys(["name", "ncla", "train", "test"])
        for s in ["train", "test"]:
            data[i][s] = {"x": [], "y": []}
            data[i][s]["x"] = _safe_load(os.path.join(file_dir, f"data{ids[i]}{s}x.bin"))
            data[i][s]["y"] = _safe_load(os.path.join(file_dir, f"data{ids[i]}{s}y.bin"))
        data[i]["ncla"] = len(np.unique(data[i]["train"]["y"].numpy()))
        data[i]["name"] = f"tinyimagenet-{ids[i]}"
    for t in data.keys():
        r = np.arange(data[t]["train"]["x"].size(0))
        r = np.array(shuffle(r, random_state=seed), dtype=int)
        nvalid = int(pc_valid * len(r))
        ivalid = torch.LongTensor(r[:nvalid])
        itrain = torch.LongTensor(r[nvalid:])
        data[t]["valid"] = {}
        data[t]["valid"]["x"] = data[t]["train"]["x"][ivalid].clone()
        data[t]["valid"]["y"] = data[t]["train"]["y"][ivalid].clone()
        data[t]["train"]["x"] = data[t]["train"]["x"][itrain].clone()
        data[t]["train"]["y"] = data[t]["train"]["y"][itrain].clone()
    n = 0
    for t in data.keys():
        taskcla.append((t, data[t]["ncla"]))
        n += data[t]["ncla"]
    data["ncla"] = n
    return (data, taskcla, size)

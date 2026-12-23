# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Adapted from Adversarial Continual Learning. See THIRD_PARTY.md.

import hashlib
import os
import pickle
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def _ensure_split(root):
    """Load the archived split when available, or build it from the original input."""
    root = Path(root)
    dest = root / "miniimagenet2"
    if all((dest / name).is_file() for name in ("train.pkl", "test.pkl")):
        return
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Incomplete split in {dest}. Restore both train.pkl and test.pkl.")

    name = "mini-imagenet-cache-train.pkl"
    if (root / name).is_file():
        raw = (root / name).read_bytes()
    elif (root / "mini-imagenet" / name).is_file():
        raw = (root / "mini-imagenet" / name).read_bytes()
    else:
        with tarfile.open(root / "mini-imagenet.tar.gz", "r:gz") as archive:
            raw = archive.extractfile(name).read()
    if hashlib.sha256(raw).hexdigest() != "669c327305e4a4ba5119dfb9f0bca82c3e9b1e487e6af05f9aaaf6124e3b5da5":
        raise ValueError("This MiniImageNet archive differs from the recorded input.")
    cache = pickle.loads(raw, encoding="latin1")
    del raw
    classes = cache["class_dict"]
    names = sorted(classes)
    if len(names) != 64 or any(len(classes[name]) != 600 for name in names):
        raise ValueError("Expected the 64-class MiniImageNet training archive.")

    # The 100 archived labels reuse source classes 0-19 and then 0-15.
    # This historical partition has image overlap between train and test.
    source_ids = list(range(64)) + list(range(20)) + list(range(16))
    rng = np.random.RandomState(1234)
    groups = []
    for source_id in source_ids:
        indices = list(classes[names[source_id]])
        rng.shuffle(indices)
        groups.append(indices)

    with TemporaryDirectory(dir=dest.parent) as temp:
        for split, lo, hi in (("train", 0, 500), ("test", 500, 600)):
            data = {
                "images": [cache["image_data"][i] for group in groups for i in group[lo:hi]],
                "labels": [label for label in range(len(groups)) for _ in range(hi - lo)],
            }
            with (Path(temp) / f"{split}.pkl").open("wb") as stream:
                pickle.dump(data, stream, protocol=3)
        Path(temp).rename(dest)


class MiniImageNet(torch.utils.data.Dataset):

    def __init__(self, root, train):
        super(MiniImageNet, self).__init__()
        if train:
            self.name = "train"
        else:
            self.name = "test"
        root = os.path.join(root, "miniimagenet2")
        with open(os.path.join(root, "{}.pkl".format(self.name)), "rb") as f:
            data_dict = pickle.load(f)
        self.data = data_dict["images"]
        self.labels = data_dict["labels"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        (img, label) = (self.data[i], self.labels[i])
        return (img, label)


class iMiniImageNet(MiniImageNet):

    def __init__(self, root, classes, train, transform=None):
        super(iMiniImageNet, self).__init__(root=root, train=train)
        self.transform = transform
        if not isinstance(classes, list):
            classes = [classes]
        self.class_mapping = {c: i for (i, c) in enumerate(classes)}
        data = []
        labels = []
        for i in range(len(self.data)):
            if self.labels[i] in classes:
                data.append(self.data[i])
                labels.append(self.class_mapping[self.labels[i]])
        self.data = np.array(data)
        self.labels = labels

    def __getitem__(self, index):
        (img, target) = (self.data[index], self.labels[index])
        if not torch.is_tensor(img):
            img = Image.fromarray(img)
            img = self.transform(img)
        return (img, target)

    def __len__(self):
        return len(self.data)


class DatasetGen(object):

    def __init__(self, args):
        super(DatasetGen, self).__init__()
        self.seed = args.seed
        self.pc_valid = args.pc_valid
        self.root = "data"
        _ensure_split(self.root)
        self.num_tasks = 20
        self.num_classes = 100
        self.inputsize = [3, 84, 84]
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.transformation = transforms.Compose(
            [
                transforms.Resize((84, 84)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        self.taskcla = [[t, int(self.num_classes / self.num_tasks)] for t in range(self.num_tasks)]
        self.dataloaders = {}
        self.num_workers = 4
        self.pin_memory = True
        # Permute classes before the first task is loaded.
        np.random.seed(self.seed)
        task_ids = np.split(np.random.permutation(self.num_classes), self.num_tasks)
        self.task_ids = [list(arr) for arr in task_ids]
        self.train_set = {}
        self.train_split = {}
        self.test_set = {}

    def get(self, task_id):
        self.dataloaders[task_id] = {}
        self.train_set[task_id] = iMiniImageNet(
            root=self.root,
            classes=self.task_ids[task_id],
            train=True,
            transform=self.transformation,
        )
        self.test_set[task_id] = iMiniImageNet(
            root=self.root,
            classes=self.task_ids[task_id],
            train=False,
            transform=self.transformation,
        )
        if len(self.train_set[task_id]) != 2500 or len(self.test_set[task_id]) != 500:
            raise ValueError("Expected 500 training and 100 test examples per class.")
        split = int(np.floor(self.pc_valid * len(self.train_set[task_id])))
        (train_split, valid_split) = torch.utils.data.random_split(
            self.train_set[task_id], [len(self.train_set[task_id]) - split, split]
        )
        self.train_split[task_id] = train_split
        train_loader = torch.utils.data.DataLoader(
            train_split,
            batch_size=2450,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=True,
        )
        valid_loader = torch.utils.data.DataLoader(
            valid_split,
            batch_size=50,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=True,
        )
        test_loader = torch.utils.data.DataLoader(
            self.test_set[task_id],
            batch_size=500,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            shuffle=True,
        )
        self.dataloaders[task_id]["train"] = {"x": [], "y": []}
        self.dataloaders[task_id]["valid"] = {"x": [], "y": []}
        for data, label in train_loader:
            self.dataloaders[task_id]["train"]["x"] = data
            self.dataloaders[task_id]["train"]["y"] = label
        for data, label in valid_loader:
            self.dataloaders[task_id]["valid"]["x"] = data
            self.dataloaders[task_id]["valid"]["y"] = label
        self.dataloaders[task_id]["test"] = {"x": [], "y": []}
        for data, label in test_loader:
            self.dataloaders[task_id]["test"]["x"] = data
            self.dataloaders[task_id]["test"]["y"] = label
        self.dataloaders[task_id]["name"] = "iMiniImageNet-{}-{}".format(
            task_id, self.task_ids[task_id]
        )
        return self.dataloaders

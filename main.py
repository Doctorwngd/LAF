"""Train LAF on a task-incremental image classification benchmark."""

import argparse
from copy import deepcopy

import numpy as np
import torch

from dataloader import cifar100, miniimagenet, tinyimagenet
from laf import estimate_protection, project_gradients, regularize, update_bases
from networks import AlexNet, BasicBlock, ResNet, alexnet_features, resnet_features

DEFAULTS = {
    "cifar100": dict(
        seed=5,
        lr=0.05,
        epochs=200,
        energy=0.970,
        increment=0.003,
        reg_lambda=0.01,
        first_lambda=0.01,
        alpha=1.25,
        activation_samples=125,
        probes=500,
        pc_valid=0.05,
        lr_patience=8,
        lr_factor=2,
        lr_min=1e-4,
    ),
    "miniimagenet": dict(
        seed=37,
        lr=0.1,
        epochs=100,
        energy=0.985,
        increment=0.00075,
        reg_lambda=0.05,
        first_lambda=0.01,
        alpha=1.0,
        activation_samples=100,
        probes=400,
        pc_valid=0.02,
        lr_patience=7,
        lr_factor=3,
        lr_min=1e-3,
    ),
    "tinyimagenet": dict(
        seed=37,
        lr=0.1,
        epochs=100,
        energy=0.980,
        increment=0.00075,
        reg_lambda=0.1,
        first_lambda=0.05,
        alpha=1.9,
        activation_samples=100,
        probes=400,
        pc_valid=0.02,
        lr_patience=7,
        lr_factor=3,
        lr_min=1e-4,
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("dataset", choices=DEFAULTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float, help="Initial learning rate per task")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, help="Maximum epochs per task")
    parser.add_argument("--energy", type=float, help="Initial subspace energy threshold")
    parser.add_argument("--increment", type=float, help="Threshold increment per task")
    parser.add_argument("--activation-samples", type=int, help="Images for activation sampling")
    parser.add_argument("--lambda", dest="reg_lambda", type=float, help="Regularization weight")
    parser.add_argument("--alpha", type=float, help="SPE exponent")
    parser.add_argument("--probes", type=int, help="Curvature gradient batches per task boundary")
    opts = parser.parse_args()
    args = argparse.Namespace(**{**DEFAULTS[opts.dataset], **vars(opts)})
    args.batch_size_test = 64
    args.probe_batch = 64
    if min(args.epochs, args.probes, args.batch_size) <= 0:
        parser.error("Epochs, probes and batch size must be positive.")
    if args.activation_samples < 2:
        parser.error("At least two activation samples are required.")
    return args


def train(args, model, device, x, y, optimizer, criterion, task_id, bases, protection):
    model.train()
    r = np.arange(x.size(0))
    np.random.shuffle(r)
    r = torch.LongTensor(r).to(device)
    x, y = x.to(device), y.to(device)
    for i in range(0, len(r), args.batch_size):
        b = r[i : i + args.batch_size]
        optimizer.zero_grad()
        loss = criterion(model(x[b])[task_id], y[b])
        loss = regularize(args, model, loss, task_id, bases, protection)
        loss.backward()
        if task_id > 0:
            project_gradients(model, bases, protection, args.dataset == "cifar100")
        optimizer.step()


def test(args, model, device, x, y, criterion, task_id):
    model.eval()
    total_loss = 0
    total_num = 0
    correct = 0
    r = np.arange(x.size(0))
    np.random.shuffle(r)
    r = torch.LongTensor(r).to(device)
    with torch.no_grad():
        for i in range(0, len(r), args.batch_size_test):
            if i + args.batch_size_test <= len(r):
                b = r[i : i + args.batch_size_test]
            else:
                b = r[i:]
            (x, y) = (x.to(device), y.to(device))
            data = x[b]
            (data, target) = (data.to(device), y[b].to(device))
            output = model(data)
            loss = criterion(output[task_id], target)
            pred = output[task_id].argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total_loss += loss.data.cpu().numpy().item() * len(b)
            total_num += len(b)
    acc = 100.0 * correct / total_num
    final_loss = total_loss / total_num
    return (final_loss, acc)


def fit_task(args, model, device, item, criterion, k, bases, protection):
    train_set, valid_set = item["train"], item["valid"]
    x, y = train_set["x"], train_set["y"]
    lr = args.lr
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    best_loss = np.inf
    best_model = None
    patience = args.lr_patience
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, x, y, optimizer, criterion, k, bases, protection)
        train_loss, train_acc = test(args, model, device, x, y, criterion, k)
        val_loss, val_acc = test(args, model, device, valid_set["x"], valid_set["y"], criterion, k)
        print(
            f"Epoch {epoch:3d} | train {train_loss:.4f} {train_acc:.2f}% | "
            f"valid {val_loss:.4f} {val_acc:.2f}% | lr {lr:.3g}"
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = deepcopy(model.state_dict())
            patience = args.lr_patience
        else:
            patience -= 1
            if patience <= 0:
                lr /= args.lr_factor
                if lr < args.lr_min:
                    break
                patience = args.lr_patience
                for group in optimizer.param_groups:
                    group["lr"] = lr
    if best_model is None:
        raise RuntimeError("No finite validation loss.")
    model.load_state_dict(best_model)


def prepare_data(args):
    """Reuse cached inputs or build them from the selected dataset's archive."""
    if args.dataset == "miniimagenet":
        dataset = miniimagenet.DatasetGen(args)
        return dataset, dataset.taskcla
    loader = cifar100 if args.dataset == "cifar100" else tinyimagenet
    # Building the cache must not advance the RNG used for model initialization.
    with torch.random.fork_rng(devices=[]):
        data, taskcla, _ = loader.get(pc_valid=args.pc_valid)
    return data, taskcla


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    alexnet = args.dataset == "cifar100"
    tiny = args.dataset == "tinyimagenet"
    if not alexnet:
        torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if alexnet or tiny:
        torch.set_float32_matmul_precision("high")
    dataset, taskcla = prepare_data(args)

    acc = np.zeros((len(taskcla), len(taskcla)))
    criterion = torch.nn.CrossEntropyLoss()
    bases, state, protection = [], [], []
    for k, _ in taskcla:
        if args.dataset == "miniimagenet":
            # Loading a task consumes random numbers before model initialization.
            data = dataset.get(k)
        else:
            data = dataset
        train_set = data[k]["train"]
        threshold = args.energy + k * args.increment
        print(f"Task {k+1}/{len(taskcla)} | {data[k]['name']} | energy {threshold:.6f}")
        if k == 0:
            if alexnet:
                model = AlexNet(taskcla).to(device)
            else:
                model = ResNet(BasicBlock, [2, 2, 2, 2], taskcla, 20, 64 if tiny else 84).to(device)
            U = []
        else:
            U = [torch.tensor(b, dtype=torch.float32, device=device) for b in bases]
            protection = estimate_protection(args, model, device, train_set, k, U, state)
        fit_task(args, model, device, data[k], criterion, k, U, protection)
        current = data[k]["test"]
        loss, score = test(args, model, device, current["x"], current["y"], criterion, k)
        print(f"Test loss {loss:.4f} | accuracy {score:.2f}%")

        extract = alexnet_features if alexnet else resnet_features
        matrices = extract(model, device, train_set["x"], args.activation_samples)
        bases = update_bases(matrices, threshold, bases, tiny)
        del matrices

        # Batch normalization uses batch statistics, including during evaluation.
        repeats = 10 if alexnet else 5
        for j in range(k + 1):
            seen = data[j]["test"]
            total = 0.0
            for _ in range(repeats):
                _, score = test(args, model, device, seen["x"], seen["y"], criterion, j)
                total += score
            acc[k, j] = total / repeats
        print("Seen task accuracies", acc[k, : k + 1].round(2))

    print(f"Final Avg Accuracy: {acc[-1].mean():.2f}%")
    bwt = np.mean((acc[-1] - np.diag(acc))[:-1])
    print(f"Backward transfer: {bwt:.2f}%")

    from results import save_accuracy

    save_accuracy(acc, args.dataset, args.seed)


if __name__ == "__main__":
    main(parse_args())

"""Subspace expansion, inverse-curvature estimation and soft protection."""

import numpy as np
import torch
from torch.nn import functional as F


def stable_svd(matrix, *, layer, stage):
    matrix = np.asarray(matrix, dtype=np.float64)
    finite = np.isfinite(matrix)
    if not finite.all():
        bad = matrix.size - int(finite.sum())
        print(
            "[stable_svd] {} layer {}: replacing {} non-finite entries".format(
                stage, layer + 1, bad
            )
        )
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=1000000.0, neginf=-1000000.0)
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError as err:
        print(
            "[stable_svd] {} layer {}: NumPy SVD failed ({}) and retrying gesvd".format(
                stage, layer + 1, err
            )
        )
    try:
        from scipy import linalg as scipy_linalg

        return scipy_linalg.svd(
            matrix, full_matrices=False, lapack_driver="gesvd", check_finite=False
        )
    except Exception as err:
        print(
            "[stable_svd] {} layer {}: gesvd failed ({}) and retrying with jitter".format(
                stage, layer + 1, err
            )
        )
    scale = max(float(np.max(np.abs(matrix))), 1.0)
    rng = np.random.default_rng(1009 * (layer + 1) + (0 if stage == "activation" else 1))
    for relative_jitter in (1e-10, 1e-08):
        perturbed = matrix + relative_jitter * scale * rng.standard_normal(matrix.shape)
        try:
            (u, s, vh) = np.linalg.svd(perturbed, full_matrices=False)
            print(
                "[stable_svd] {} layer {}: recovered with relative jitter {:.0e}".format(
                    stage, layer + 1, relative_jitter
                )
            )
            return (u, s, vh)
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError(
        "SVD did not converge after gesvd and deterministic jitter retries ({} layer {})".format(
            stage, layer + 1
        )
    )


def update_bases(mat_list, threshold, feature_list, tiny):
    def decompose(matrix, *, layer, stage):
        if tiny:
            return stable_svd(matrix, layer=layer, stage=stage)
        return np.linalg.svd(matrix, full_matrices=False)

    if not feature_list:
        for i in range(len(mat_list)):
            activation = mat_list[i]
            (U, S, Vh) = decompose(activation, layer=i, stage="activation")
            sval_total = (S**2).sum()
            sval_ratio = S**2 / sval_total
            r = np.sum(np.cumsum(sval_ratio) < threshold)
            feature_list.append(U[:, 0:r])
    else:
        for i in range(len(mat_list)):
            activation = mat_list[i]
            (U1, S1, Vh1) = decompose(activation, layer=i, stage="activation")
            sval_total = (S1**2).sum()
            # Only add directions outside the previously retained subspace.
            act_hat = activation - np.dot(
                np.dot(feature_list[i], feature_list[i].transpose()), activation
            )
            (U, S, Vh) = decompose(act_hat, layer=i, stage="residual")
            sval_hat = (S**2).sum()
            sval_ratio = S**2 / sval_total
            accumulated_sval = (sval_total - sval_hat) / sval_total
            r = 0
            for ii in range(sval_ratio.shape[0]):
                if accumulated_sval < threshold:
                    accumulated_sval += sval_ratio[ii]
                    r += 1
                else:
                    break
            if r == 0:
                continue
            Ui = np.hstack((feature_list[i], U[:, 0:r]))
            if Ui.shape[1] > Ui.shape[0]:
                feature_list[i] = Ui[:, 0 : Ui.shape[0]]
            else:
                feature_list[i] = Ui
    return feature_list


def alexnet_update(
    P: torch.Tensor, g_vec: torch.Tensor, trace_target: float, eps: float = 1e-08
) -> torch.Tensor:
    g = g_vec.view(-1)
    Pg = P.matmul(g)
    denom = (1.0 + torch.dot(g, Pg)).clamp(min=eps)
    P = P - torch.outer(Pg, Pg) / denom
    tr = torch.diagonal(P).sum().clamp(min=eps)
    P = P * (trace_target / tr)
    return P


def resnet_update(Pk, g_vec, trace_target=None, eps=1e-08):
    Pg = Pk.mv(g_vec)
    denom = 1.0 + g_vec.dot(Pg) + eps
    Pk_new = Pk - Pg.unsqueeze(1).mm(Pg.unsqueeze(0)) / denom
    if trace_target is not None and trace_target > 0:
        tr = torch.trace(Pk_new)
        if tr.abs() > eps:
            Pk_new = Pk_new * (trace_target / tr)
    return Pk_new


def alexnet_protection(
    Pk: torch.Tensor, Uk: torch.Tensor, eps: float = 1e-08, alpha: float = 1.0
) -> torch.Tensor:
    B = Uk.t().mm(Pk).mm(Uk)
    r = B.size(0)
    I_r = torch.eye(r, device=Pk.device, dtype=Pk.dtype)
    A = I_r - B
    A = 0.5 * (A + A.t())
    try:
        (eigvals, eigvecs) = torch.linalg.eigh(A)
    except RuntimeError:
        A = A + eps * torch.eye(A.size(0), device=A.device, dtype=A.dtype)
        (eigvals, eigvecs) = torch.linalg.eigh(A)
    eigvals = eigvals.clamp(min=0.0, max=1.0)
    if alpha is not None and float(alpha) > 1.0:
        one = torch.tensor(1.0, device=Pk.device, dtype=Pk.dtype)
        eigvals = one - (one - eigvals).pow(float(alpha))
        eigvals = eigvals.clamp(min=0.0, max=1.0)
    A_clipped = (eigvecs * eigvals.unsqueeze(0)).mm(eigvecs.t())
    I = torch.eye(A_clipped.size(0), device=A_clipped.device, dtype=A_clipped.dtype)
    diag = torch.diag(A_clipped.diag())
    off_mask = 1.0 - I
    off = A_clipped * off_mask
    A_out = diag + off
    return A_out


def resnet_protection(Pk, Uk, alpha=1.25):
    if not isinstance(Uk, torch.Tensor):
        Uk = torch.tensor(Uk, dtype=torch.float32, device=Pk.device)
    B = Uk.t().mm(Pk).mm(Uk)
    A = torch.eye(B.size(0), device=Pk.device, dtype=Pk.dtype) - 0.5 * (B + B.t())
    (evals, evecs) = torch.linalg.eigh(A)
    evals = evals.clamp(min=0.0, max=1.0)
    A = (evecs * evals.unsqueeze(0)).mm(evecs.t())
    if alpha is not None and alpha != 1.0:
        I = torch.eye(A.size(0), device=A.device, dtype=A.dtype)
        M = I - A
        (evals2, evecs2) = torch.linalg.eigh(M)
        evals2 = evals2.clamp(min=0.0)
        evals2 = torch.pow(evals2, float(alpha))
        M2 = (evecs2 * evals2.unsqueeze(0)).mm(evecs2.t())
        A = I - M2
    (evals3, evecs3) = torch.linalg.eigh(A)
    evals3 = evals3.clamp(min=0.0, max=1.0)
    A_out = (evecs3 * evals3.unsqueeze(0)).mm(evecs3.t())
    return A_out


def protected_weights(model, alexnet):
    if alexnet:
        return [p for i, p in enumerate(model.parameters()) if i < 15 and p.ndim != 1]
    return [p for p in model.parameters() if p.ndim == 4]


def probe_signal(logits, target, alexnet):
    if alexnet:
        # Use the highest-scoring competitor for the margin probe.
        rows = torch.arange(logits.size(0), device=logits.device)
        with torch.no_grad():
            masked = logits.clone()
            masked[rows, target] = -1e30
            competitor = masked.argmax(dim=1)
        signal = torch.zeros_like(logits)
        signal[rows, competitor] = 1.0
        signal[rows, target] = -1.0
        return signal

    labels = F.one_hot(target, num_classes=logits.size(1)).float()
    return labels - F.softmax(logits / 1.0, dim=1)


@torch.no_grad()
def estimate_protection(args, model, device, train_set, task_id, bases, state):
    """Probe old heads with current inputs. Keep each layer's P across tasks."""
    alexnet = args.dataset == "cifar100"
    weights = protected_weights(model, alexnet)
    if not state:
        for p in weights:
            width = p.numel() // p.size(0)
            state.append(torch.eye(width, dtype=torch.float32, device=device))

    was_training = model.training
    model.eval()
    x = train_set["x"].to(device)
    y = train_set["y"].to(device)
    # Each old head advances its own cursor through current-task batches.
    offsets = [0] * task_id
    for step in range(args.probes):
        head = step % task_id
        start = offsets[head] if offsets[head] < x.size(0) else 0
        end = min(start + args.probe_batch, x.size(0))
        offsets[head] = end
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(x[start:end])[head]
            signal = probe_signal(logits, y[start:end], alexnet)
            (logits * signal).sum().backward()
        for i, p in enumerate(weights):
            gradient = p.grad.reshape(p.size(0), -1).mean(dim=0)
            trace = float(state[i].size(0))
            if alexnet:
                state[i] = alexnet_update(state[i], gradient, trace, eps=0)
            else:
                state[i] = resnet_update(state[i], gradient, trace)

    model.train(was_training)
    project = alexnet_protection if alexnet else resnet_protection
    if len(bases) != len(state):
        raise ValueError("Expected one activation basis per protected layer.")
    return [project(P, U, alpha=args.alpha) for P, U in zip(state, bases)]


def protected_component(G, U, S):
    # Weights use [output, input] layout, so protection acts on the right.
    return torch.mm(torch.mm(torch.mm(G, U), S), U.t())


def regularize(args, model, loss, task_id, bases, protection):
    alexnet = args.dataset == "cifar100"
    if alexnet and task_id == 9:
        return loss

    if task_id == 0:
        weights = [
            p
            for i, (name, p) in enumerate(model.named_parameters())
            if "weight" in name
            and "bn" not in name
            and "fc3" not in name
            and p.ndim != 1
            and (not alexnet or i < 15)
        ]
    else:
        weights = protected_weights(model, alexnet)

    grads = torch.autograd.grad(
        loss, weights, create_graph=True, retain_graph=True, allow_unused=True
    )
    reg = loss.new_zeros(())
    for i, grad in enumerate(grads):
        if grad is None:
            continue
        G = grad.reshape(grad.size(0), -1)
        if task_id == 0 or alexnet:
            coef = args.first_lambda if task_id == 0 else args.reg_lambda
            reg = reg + coef * torch.linalg.norm(G, ord="fro")
        else:
            projected = protected_component(G, bases[i], protection[i])
            magnitude = torch.linalg.norm(G, ord="fro")
            energy = projected.pow(2).mean()
            # The normalization remains in the computation graph.
            weight = args.reg_lambda * (magnitude / (energy + 1e-8)) * 1.0
            if args.dataset == "miniimagenet":
                reg = reg + weight * projected.pow(2).mean()
            else:
                reg = reg + weight * energy
    return loss + reg


@torch.no_grad()
def project_gradients(model, bases, protection, alexnet):
    """Remove the protected component after differentiating the regularized loss."""
    for p, U, S in zip(protected_weights(model, alexnet), bases, protection):
        G = p.grad.view(p.size(0), -1)
        p.grad.copy_((G - 1.0 * protected_component(G, U, S)).view_as(p))
    for i, p in enumerate(model.parameters()):
        if p.ndim == 1 and (not alexnet or i < 15):
            p.grad.zero_()

"""Train MADRDIF on a held-out sensor split and save its best checkpoint."""

import argparse
import logging
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn, optim

from madrdif import MODEL_VARIANTS
from madrdif.model import MADRDIF
from .dataset_io import (
    calculate_random_walk_matrix,
    load_metr_la_rdata,
    load_pems04_data,
    load_pems08_data,
    load_pemsbay_data,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("metr", "pemsbay", "pems04", "pems08"), default="pems04")
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default="full")
    parser.add_argument("--frequency-prefill", choices=("observed", "historical"), default="observed")
    parser.add_argument("--seed", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.0005)
    parser.add_argument("--n_s", type=int, default=157, help="Sampled training nodes")
    parser.add_argument("--n_m", type=int, default=75, help="Masked nodes per training window")
    parser.add_argument("--n_u", type=int, default=150, help="Held-out nodes in the test split")
    parser.add_argument("--h", type=int, default=25, help="Time steps per window")
    parser.add_argument("--residual", type=int, default=32)
    parser.add_argument("--dilation", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--subgraph", type=int, default=10)
    parser.add_argument("--feed", type=int, default=256)
    parser.add_argument("--head", type=int, default=4)
    parser.add_argument("--id", type=int, default=1)
    parser.add_argument("--gid", type=int, default=1)
    parser.add_argument("--gpu_id", type=int, default=0)
    return parser.parse_args()


def load_data(dataset, seed):
    """Load the graph, temporal features, and the archived sensor holdout."""
    if dataset == "metr":
        adjacency, speeds = load_metr_la_rdata()
        speeds = speeds[:, 0:1, :].transpose(2, 0, 1)
    elif dataset == "pems04":
        speeds, adjacency = load_pems04_data()
        speeds = speeds[:, :, 2:]
    elif dataset == "pems08":
        speeds, adjacency = load_pems08_data()
        speeds = speeds[:, :, 2:]
    elif dataset == "pemsbay":
        speeds, adjacency = load_pemsbay_data()
        speeds = speeds.T[..., None]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    steps_per_day = 288
    time_of_day = [(i % steps_per_day) / steps_per_day for i in range(speeds.shape[0])]
    day_of_week = [(i // steps_per_day) % 7 for i in range(speeds.shape[0])]
    time_of_day = np.tile(time_of_day, [1, speeds.shape[1], 1]).transpose(2, 1, 0)
    day_of_week = np.tile(day_of_week, [1, speeds.shape[1], 1]).transpose(2, 1, 0)
    data = np.concatenate((speeds, time_of_day, day_of_week), axis=-1)

    split = int(data.shape[0] * 0.7)
    training_data = data[:split]
    mean = training_data[:, :, 0].mean()
    std = training_data[:, :, 0].std()
    print("training_set", training_data.shape)
    with np.load(f"data/{dataset}/testnode.npz", allow_pickle=False) as splits:
        held_out = splits[f"arr_{seed - 1}"]
    print("test_node:")
    print(held_out)
    unknown_nodes = set(held_out)
    training_nodes = list(set(range(data.shape[1])) - unknown_nodes)
    training_graph = adjacency[:, training_nodes][training_nodes, :]
    return adjacency, training_data[:, training_nodes, :], data[split:], unknown_nodes, training_graph, mean, std


def graph_supports(adjacency, device):
    forward = calculate_random_walk_matrix(adjacency).T.astype("float32")
    backward = calculate_random_walk_matrix(adjacency.T).T.astype("float32")
    return torch.from_numpy(forward).to(device), torch.from_numpy(backward).to(device)


def test_error(model, unknown_nodes, test_data, adjacency, mean, std, window, device):
    """Evaluate held-out sensors in complete windows, excluding raw zeros."""
    length = test_data.shape[0] // window * window
    test_inputs = (test_data * (test_data != 0)).astype("float32")
    truth = test_inputs[:length, :, 0].copy()
    known_mask = np.ones(test_data.shape)
    known_mask[:, list(unknown_nodes), :] = 0
    prediction = np.zeros((length, test_inputs.shape[1]))
    forward, backward = graph_supports(adjacency, device)

    depth_features = None
    for start in range(0, length, window):
        stop = start + window
        inputs = test_inputs[start:stop] * known_mask[start:stop]
        inputs[:, :, :1] = (inputs[:, :, :1] - mean) / std
        values = torch.from_numpy(inputs[None].astype("float32")).to(device)
        reconstruction, depth_features = model(values, forward, backward)
        prediction[start:stop] = reconstruction[0].detach().cpu().numpy()

    prediction = prediction * std + mean
    known = known_mask[:length, :, 0] == 1
    prediction[known] = truth[known]
    prediction[truth == 0] = 0
    count = np.count_nonzero(~known & (truth != 0))
    if count == 0:
        raise ValueError("The test split contains no valid held-out speeds in complete windows")
    error = prediction - truth
    mae = np.sum(np.abs(error)) / count
    rmse = np.sqrt(np.sum(error * error) / count)
    mape = np.sum(np.abs(error) / (truth + 1e-5)) / count
    return mae, rmse, mape, prediction, truth, depth_features


def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False


def main():
    args = parse_args()
    seed_torch(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}")
    dataset = args.dataset
    log_dir = Path("log") / dataset
    model_dir = Path("model") / dataset
    result_dir = Path("result_best") / dataset
    for directory in (log_dir, model_dir, result_dir):
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=log_dir / f"{args.gid}.log", level=logging.INFO)
    logging.info("MADRDIF configuration: %s", vars(args))

    adjacency, train_data, test_data, unknown_nodes, train_graph, mean, std = load_data(dataset, args.seed)
    if len(unknown_nodes) != args.n_u:
        raise ValueError(f"Holdout has {len(unknown_nodes)} nodes, expected {args.n_u}")
    model = MADRDIF(
        missing_speed_value=-float(mean) / float(std),
        variant=args.variant,
        frequency_prefill=args.frequency_prefill,
        history_steps=args.h,
        residual_channels=args.residual,
        dilation_channels=args.dilation,
        blocks=args.blocks,
        layers_per_block=args.layers,
        graph_top_k=args.subgraph,
        feed_forward_dim=args.feed,
        attention_heads=args.head,
    ).to(device)
    mse = nn.MSELoss()
    mae = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    print(f"Training MADRDIF {args.variant} on {dataset}, GPU {args.gpu_id}, seed {args.seed}", flush=True)
    best_score = float("inf")
    best = None
    stale_epochs = 0
    window = args.h
    num_batches = train_data.shape[0] // (window * args.batch_size)
    for epoch in range(args.epochs):
        started = time.time()
        for _ in range(num_batches):
            starts = np.random.randint(0, high=train_data.shape[0] - window, size=args.batch_size, dtype="l")
            sampled = list(set(random.sample(range(train_data.shape[1]), args.n_s)))
            inputs = np.array([train_data[start:start + window, sampled] for start in starts])
            observation = np.ones(inputs.shape)
            observation[inputs == 0] = 0
            observation[..., 1:3] = 1
            retained = np.ones(inputs.shape)
            for batch_index in range(args.batch_size):
                hidden = random.sample(range(args.n_s), args.n_m)
                retained[batch_index, :, hidden] = 0

            masked = inputs * observation * retained
            masked[..., 0] = (masked[..., 0] - mean) / std
            values = torch.from_numpy(masked.astype("float32")).to(device)
            valid = torch.from_numpy(observation.astype("float32")).to(device)[..., 0]
            forward, backward = graph_supports(train_graph[sampled, :][:, sampled], device)
            targets = torch.from_numpy((inputs[..., :1] - mean) / std).to(device)[..., 0].float()

            optimizer.zero_grad()
            reconstruction, _ = model(values, forward, backward)
            loss = mse(reconstruction * valid, targets * valid) + mae(reconstruction * valid, targets * valid)
            loss.backward()
            optimizer.step()

        test_mae, test_rmse, test_mape, prediction, truth, features = test_error(
            model, unknown_nodes, test_data, adjacency, mean, std, window, device
        )
        print(epoch, test_mae, test_rmse, test_mape, "time=", time.time() - started, flush=True)
        if test_mae < best_score:
            best_score = test_mae
            best = (epoch, test_mae, test_rmse, test_mape)
            torch.save(model.state_dict(), model_dir / f"best_model{args.id}.pt")
            np.savez(result_dir / f"{args.id}result.npz", pred=prediction, truth=truth,
                     unknow_set=list(unknown_nodes), Ad=features.detach().cpu().numpy())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stop at epoch {epoch}", flush=True)
                break

    if best is None:
        raise RuntimeError("Training did not produce a finite test MAE")
    message = "best test epoch=%s, test_mae=%s, test_rmse=%s, test_mape=%s" % best
    logging.info(message)
    print(message, flush=True)


if __name__ == "__main__":
    main()

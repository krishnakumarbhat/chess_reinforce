"""Train a chess transformer by self-play with policy gradients (PPO).

Each round: play games against itself, then make the moves of the winner more
likely and the moves of the loser less likely. The value head learns to guess
the result, and only the surprise (result minus guess) changes the policy.
"""
import argparse
import json
import logging
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.chess_transformer import create_chess_transformer
from src.training.self_play import capture_player, match, play_games, random_player


def ppo_loss(logits, values, batch, clip=0.2, entropy_weight=0.01):
    """Policy gradient with a limit on how far one round may change a move (PPO)."""
    log_probs = logits.masked_fill(~batch["legal"], float("-inf")).log_softmax(1)
    chosen = log_probs.gather(1, batch["action"][:, None]).squeeze(1)
    ratio = (chosen - batch["log_prob"]).exp()
    surprise = batch["surprise"]
    policy = -torch.min(ratio * surprise, ratio.clamp(1 - clip, 1 + clip) * surprise).mean()
    value = F.mse_loss(values.squeeze(1), batch["result"])
    entropy = -(log_probs.exp() * log_probs.masked_fill(~batch["legal"], 0.0)).sum(1).mean()
    return policy + 0.5 * value - entropy_weight * entropy, {
        "policy": policy.item(), "value": value.item(), "entropy": entropy.item()}


def train_round(model, optimizer, device, steps, batch_size=1024, epochs=2):
    """Learn from the games that were just played."""
    model.train()
    data = {
        "state": torch.stack([s.state for s in steps]),
        "legal": torch.stack([s.legal for s in steps]),
        "action": torch.tensor([s.action for s in steps]),
        "log_prob": torch.tensor([s.log_prob for s in steps]),
        "result": torch.tensor([s.result for s in steps]),
        "surprise": torch.tensor([s.result - s.value for s in steps]),
    }
    parts = []
    for _ in range(epochs):
        for index in torch.randperm(len(steps)).split(batch_size):
            batch = {k: v[index].to(device) for k, v in data.items()}
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                logits, values = model(batch["state"])
            loss, part = ppo_loss(logits.float(), values.float(), batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            parts.append(part)
    return {k: sum(p[k] for p in parts) / len(parts) for k in parts[0]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--games", type=int, default=128, help="self-play games in one round")
    parser.add_argument("--max-moves", type=int, default=120, help="a game is cut after this many half moves")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/self_play"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_chess_transformer(args.d_model, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    args.out.mkdir(parents=True, exist_ok=True)
    history, start = [], time.time()
    for number in range(args.rounds + 1):
        row = {"round": number}
        if number:
            steps, boards = play_games(model, device, args.games, args.max_moves)
            row |= train_round(model, optimizer, device, steps)
            row["mates"] = sum(b.is_checkmate() for b in boards) / len(boards)
        if number % args.eval_every == 0 or number == args.rounds:
            row["random"] = match(model, device, random_player, args.eval_games)
            row["capture"] = match(model, device, capture_player, args.eval_games)
            torch.save({"model": model.state_dict(), "args": vars(args) | {"out": str(args.out)}}, args.out / "model.pt")
        row["seconds"] = round(time.time() - start)
        history.append(row)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
        logging.info(json.dumps(row))
    return history


if __name__ == "__main__":
    main()

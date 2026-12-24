"""Games of the model against itself or against a simple player, many at the same time."""
import random
from dataclasses import dataclass
from typing import Callable, List, Optional

import chess
import torch

from .train_utils import board_to_tensor, index_to_move, legal_moves_mask

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
Player = Callable[[chess.Board], chess.Move]


@dataclass
class Step:
    """One decision of the model. `result` is the end of the game for the player who moved."""

    state: torch.Tensor
    legal: torch.Tensor
    action: int
    turn: bool
    log_prob: float
    value: float
    result: float = 0.0


def random_player(board: chess.Board) -> chess.Move:
    return random.choice(list(board.legal_moves))


def capture_player(board: chess.Board) -> chess.Move:
    """Takes the most valuable piece it can, otherwise plays at random."""
    def gain(move: chess.Move) -> float:
        piece = board.piece_type_at(move.to_square)
        return PIECE_VALUE.get(piece, 0) + random.random() / 2
    return max(board.legal_moves, key=gain)


def material(board: chess.Board) -> int:
    """White pieces minus black pieces."""
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK)))
               for kind, value in PIECE_VALUE.items())


def result_for_white(board: chess.Board) -> float:
    """1, 0 or -1 for a finished game. A game that was cut counts at most half, by material."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return max(-0.5, min(0.5, material(board) / 20))
    return 0.0 if outcome.winner is None else 1.0 if outcome.winner == chess.WHITE else -1.0


@torch.no_grad()
def choose_moves(model, boards: List[chess.Board], device, temperature: float):
    """One step for each board. Temperature 0 takes the best move."""
    states = torch.stack([board_to_tensor(b) for b in boards])
    legal = torch.stack([legal_moves_mask(b) for b in boards])
    logits, values = model(states.to(device))
    logits = logits.masked_fill(~legal.to(device), float("-inf"))
    if temperature == 0:
        actions = logits.argmax(1)
    else:
        actions = torch.multinomial((logits / temperature).softmax(1), 1).squeeze(1)
    log_probs = logits.log_softmax(1).gather(1, actions[:, None]).squeeze(1)
    return [Step(*row) for row in zip(states, legal, actions.tolist(), [b.turn for b in boards],
                                      log_probs.tolist(), values.squeeze(1).tolist())]


def play_games(model, device, games: int, max_moves: int = 160, temperature: float = 1.0,
               opponent: Optional[Player] = None):
    """Play `games` games at once. Without an opponent the model plays both sides.

    With an opponent the model has white in every second game.
    Returns the steps of the model and the final boards.
    """
    was_training = model.training
    model.eval()
    boards = [chess.Board() for _ in range(games)]
    steps: List[List[Step]] = [[] for _ in boards]
    for _ in range(max_moves):
        live = [i for i, b in enumerate(boards) if not b.is_game_over() and not b.can_claim_fifty_moves()
                and not b.is_repetition(3)]
        if not live:
            break
        mine = [i for i in live if opponent is None or boards[i].turn == (i % 2 == 0)]
        if mine:
            for i, step in zip(mine, choose_moves(model, [boards[i] for i in mine], device, temperature)):
                steps[i].append(step)
                boards[i].push(index_to_move(step.action, boards[i]))
        if opponent is not None:
            for i in set(live) - set(mine):
                boards[i].push(opponent(boards[i]))
    for board, game in zip(boards, steps):
        white = result_for_white(board)
        for step in game:
            step.result = white if step.turn == chess.WHITE else -white
    model.train(was_training)
    return [step for game in steps for step in game], boards


def match(model, device, opponent: Player, games: int = 100, max_moves: int = 200, temperature: float = 0.3) -> dict:
    """Wins, draws and losses of the model. Games that were cut count as draws."""
    _, boards = play_games(model, device, games, max_moves, temperature, opponent)
    count = {"wins": 0, "draws": 0, "losses": 0}
    for i, board in enumerate(boards):
        outcome = board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            count["draws"] += 1
        else:
            count["wins" if outcome.winner == (i % 2 == 0) else "losses"] += 1
    count["score"] = (count["wins"] + 0.5 * count["draws"]) / games
    return count

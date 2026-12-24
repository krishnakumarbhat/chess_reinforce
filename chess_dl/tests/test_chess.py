import random

import chess
import pytest
import torch

from main import ppo_loss, train_round
from src.models.chess_transformer import ChessTransformer
from src.training.self_play import Step, match, play_games, random_player, result_for_white
from src.training.train_utils import POLICY_SIZE, board_to_tensor, index_to_move, legal_moves_mask, move_to_index

CPU = torch.device("cpu")


def random_boards(games=30, seed=0):
    random.seed(seed)
    for _ in range(games):
        board = chess.Board()
        while not board.is_game_over() and board.ply() < 200:
            yield board.copy(stack=False)
            board.push(random.choice(list(board.legal_moves)))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return ChessTransformer(d_model=16, nhead=2, num_layers=1, dim_feedforward=32, dropout=0.0)


def test_every_square_has_its_own_row():
    board = chess.Board()
    rows = board_to_tensor(board)
    assert rows.sum(1).tolist() == [1] * 16 + [0] * 32 + [1] * 16
    assert rows[chess.E1].argmax() == chess.KING - 1
    assert rows[chess.E8].argmax() == chess.KING - 1 + 6


def test_the_player_to_move_sees_the_own_side_first():
    position = chess.Board("4k3/8/8/8/8/8/PPP5/4K3 w - - 0 1")
    other = position.copy()
    other.turn = chess.BLACK
    assert not torch.equal(board_to_tensor(position), board_to_tensor(other))
    assert torch.equal(board_to_tensor(position), board_to_tensor(position.mirror()))


def test_every_legal_move_has_one_number_and_comes_back():
    promotions = [chess.Board("1n6/P6k/8/8/8/8/p6K/1N6 w - - 0 1"), chess.Board("1n6/P6k/8/8/8/8/p6K/1N6 b - - 0 1")]
    assert all(any(m.promotion for m in b.legal_moves) for b in promotions)
    for board in [*random_boards(), *promotions]:
        moves = list(board.legal_moves)
        numbers = [move_to_index(m, board.turn) for m in moves]
        assert len(set(numbers)) == len(moves) and 0 <= min(numbers) and max(numbers) < POLICY_SIZE
        assert [index_to_move(n, board) for n in numbers] == moves
        assert legal_moves_mask(board).sum() == len(moves)


def test_a_position_does_not_see_the_other_games_in_the_batch(model):
    states = torch.stack([board_to_tensor(b) for b in list(random_boards(1))[:20]])
    with torch.no_grad():
        together, alone = model(states)[0], torch.cat([model(s[None])[0] for s in states])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)


def test_results_belong_to_the_player_who_moved(model):
    steps, boards = play_games(model, CPU, games=8, max_moves=60)
    assert len(steps) == sum(b.ply() for b in boards)
    start = 0
    for board in boards:
        game = steps[start:start + board.ply()]
        start += board.ply()
        white = result_for_white(board)
        assert [s.result for s in game] == [white if i % 2 == 0 else -white for i in range(len(game))]


def test_mate_counts_one_and_a_cut_game_at_most_half():
    mate = chess.Board("6k1/5ppp/8/8/8/8/8/K2R4 w - - 0 1")
    assert 0 < result_for_white(mate) <= 0.5
    mate.push_uci("d1d8")
    assert result_for_white(mate) == 1.0


@pytest.mark.parametrize("result", [1.0, -1.0])
def test_winning_moves_get_more_likely_and_losing_moves_less(model, result):
    board = chess.Board()
    state, legal = board_to_tensor(board), legal_moves_mask(board)
    action = move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)

    def log_prob():
        logits = model(state[None])[0].detach()[0]
        return logits.masked_fill(~legal, float("-inf")).log_softmax(0)[action].item()

    before = log_prob()
    steps = [Step(state, legal, action, chess.WHITE, before, 0.0, result) for _ in range(8)]
    train_round(model, torch.optim.SGD(model.parameters(), lr=0.01), CPU, steps, epochs=1)
    assert (log_prob() - before) * result > 0


def test_one_round_cannot_push_a_move_without_limit():
    batch = {"legal": torch.ones(1, 3, dtype=torch.bool), "action": torch.tensor([0]),
             "log_prob": torch.tensor([-1.0]), "surprise": torch.tensor([1.0]), "result": torch.tensor([1.0])}
    logits = torch.tensor([[5.0, 0.0, 0.0]], requires_grad=True)  # already far more likely than before
    loss, _ = ppo_loss(logits, torch.ones(1, 1), batch, entropy_weight=0.0)
    loss.backward()
    assert logits.grad.abs().max() == 0


def test_match_counts_every_game(model):
    count = match(model, CPU, random_player, games=6, max_moves=20)
    assert count["wins"] + count["draws"] + count["losses"] == 6

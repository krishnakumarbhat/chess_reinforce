"""Boards and moves as numbers, always seen by the player whose turn it is."""
import chess
import torch

UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)
# 64 x 64 moves from square to square (a pawn that arrives becomes a queen),
# then 3 smaller promotions x 8 files x 3 directions.
POLICY_SIZE = 64 * 64 + len(UNDERPROMOTIONS) * 8 * 3


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """64 squares x 12 channels: own pieces 0 to 5, pieces of the other side 6 to 11.

    For black the board is turned, so the own side always plays up the board.
    """
    tensor = torch.zeros(64, 12)
    for square, piece in board.piece_map().items():
        own = piece.color == board.turn
        tensor[_turn(square, board.turn), piece.piece_type - 1 + (0 if own else 6)] = 1
    return tensor


def _turn(square: int, color: bool) -> int:
    return square if color == chess.WHITE else chess.square_mirror(square)


def move_to_index(move: chess.Move, turn: bool) -> int:
    """Number of a move for the player `turn`, below POLICY_SIZE."""
    start, end = _turn(move.from_square, turn), _turn(move.to_square, turn)
    if move.promotion in UNDERPROMOTIONS:
        direction = chess.square_file(end) - chess.square_file(start) + 1
        kind = UNDERPROMOTIONS.index(move.promotion)
        return 64 * 64 + (kind * 8 + chess.square_file(start)) * 3 + direction
    return start * 64 + end


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """The move behind a number. Needs the board to know who moves and what stands there."""
    if index >= 64 * 64:
        rest, direction = divmod(index - 64 * 64, 3)
        kind, file = divmod(rest, 8)
        start, end = chess.square(file, 6), chess.square(file + direction - 1, 7)
        return chess.Move(_turn(start, board.turn), _turn(end, board.turn), UNDERPROMOTIONS[kind])
    start, end = divmod(index, 64)
    move = chess.Move(_turn(start, board.turn), _turn(end, board.turn))
    if chess.square_rank(end) == 7 and board.piece_type_at(move.from_square) == chess.PAWN:
        move.promotion = chess.QUEEN
    return move


def legal_moves_mask(board: chess.Board) -> torch.Tensor:
    """True for every legal move."""
    mask = torch.zeros(POLICY_SIZE, dtype=torch.bool)
    mask[[move_to_index(move, board.turn) for move in board.legal_moves]] = True
    return mask

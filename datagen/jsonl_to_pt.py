#!/usr/bin/env python3
"""
Convert JSONL to compact .pt tensors for fast training.

Compact encoding: 34 bytes per position (vs 4KB for float32 tensors)
- 32 bytes: board (4 bits per square: 3-bit piece type + 1-bit color)
- 1 byte: metadata (side to move, castling, en passant)
- 1 byte: phase

Expanded on-the-fly to 16x8x8 float32 during training on GPU.

Usage:
    python datagen/jsonl_to_pt.py -i data/elite_human.jsonl -o data/elite_human.pt
    python datagen/jsonl_to_pt.py -i data/elite_human.jsonl -o data/elite_human.pt --show-progress
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import chess


# =============================================================================
# Compact Encoding (34 bytes per position)
# =============================================================================
#
# Per-square (4 bits):
#   Bits 0-2: piece type (0=empty, 1=P, 2=N, 3=B, 4=R, 5=Q, 6=K)
#   Bit 3:    color (0=white, 1=black), ignored if empty
#
# Board layout (32 bytes):
#   Byte N contains squares 2N (low nibble) and 2N+1 (high nibble)
#   Square index = file * 8 + rank (matching existing codebase convention)
#
# Position metadata (1 byte, index 32):
#   Bit 0:    side to move (0=white, 1=black)
#   Bit 1:    white kingside castling
#   Bit 2:    white queenside castling
#   Bit 3:    black kingside castling
#   Bit 4:    black queenside castling
#   Bits 5-7: en passant file (0-7), 7 = no ep (overloaded, file h rare for ep)
#
# Move metadata (1 byte, index 33):
#   Bit 0:    is_capture
#   Bit 1:    is_check
#   Bits 2-7: reserved
# =============================================================================

PIECE_TYPE_MAP = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}


def encode_board_compact(board: chess.Board, is_capture: bool = False, is_check: bool = False) -> bytes:
    """Encode board + move metadata to 34 bytes. Uses piece_map() for single-call piece lookup."""
    data = bytearray(34)

    # Get all pieces at once (avoids 64 individual piece_at calls)
    piece_map = board.piece_map()

    for sq, piece in piece_map.items():
        piece_type = PIECE_TYPE_MAP[piece.piece_type]
        color_bit = 0 if piece.color else 8  # white=0, black=8
        nibble = piece_type | color_bit

        byte_idx = sq // 2
        if sq % 2 == 0:
            data[byte_idx] |= nibble  # low nibble
        else:
            data[byte_idx] |= (nibble << 4)  # high nibble

    # Position metadata byte (index 32)
    meta = 0
    if not board.turn:  # black to move
        meta |= 1
    if board.has_kingside_castling_rights(chess.WHITE):
        meta |= 2
    if board.has_queenside_castling_rights(chess.WHITE):
        meta |= 4
    if board.has_kingside_castling_rights(chess.BLACK):
        meta |= 8
    if board.has_queenside_castling_rights(chess.BLACK):
        meta |= 16

    if board.ep_square is not None:
        ep_file = chess.square_file(board.ep_square)
        meta |= (ep_file << 5)
    else:
        meta |= (7 << 5)  # 7 = no en passant

    data[32] = meta

    # Move metadata byte (index 33)
    move_meta = 0
    if is_capture:
        move_meta |= 1
    if is_check:
        move_meta |= 2
    data[33] = move_meta

    return bytes(data)


def uci_to_labels(uci_move: str) -> tuple[int, int, int]:
    """Convert UCI move to (from_sq, to_sq, promotion) labels."""
    from_file = ord(uci_move[0]) - ord('a')
    from_rank = int(uci_move[1]) - 1
    to_file = ord(uci_move[2]) - ord('a')
    to_rank = int(uci_move[3]) - 1

    from_sq = from_file * 8 + from_rank
    to_sq = to_file * 8 + to_rank

    if len(uci_move) > 4:
        promo_map = {'q': 1, 'r': 2, 'b': 3, 'n': 4}
        promotion = promo_map.get(uci_move[4].lower(), 0)
    else:
        promotion = 0

    return from_sq, to_sq, promotion


def get_phase(ply: int) -> int:
    """Classify position into game phase (0=opening, 1=middlegame, 2=endgame)."""
    if ply <= 20:
        return 0
    elif ply <= 60:
        return 1
    else:
        return 2


def preprocess(input_path: str, output_path: str, limit: int = None, show_progress: bool = False):
    """Convert JSONL to compact .pt file."""

    print(f"Reading {input_path}...")
    start = time.time()

    # Count lines for progress bar and pre-allocation
    print("Counting lines...")
    with open(input_path, 'r') as f:
        total_lines = sum(1 for _ in f)
    if limit:
        total_lines = min(total_lines, limit)
    print(f"Found {total_lines:,} positions")

    # Pre-allocate arrays (no append + stack overhead)
    boards = np.zeros((total_lines, 34), dtype=np.uint8)
    from_sqs = np.zeros(total_lines, dtype=np.int16)
    to_sqs = np.zeros(total_lines, dtype=np.int16)
    promos = np.zeros(total_lines, dtype=np.int8)
    scores = np.zeros(total_lines, dtype=np.float32)
    phases = np.zeros(total_lines, dtype=np.int8)

    # Progress bar setup
    if show_progress:
        try:
            from tqdm import tqdm
            iterator_wrapper = lambda x: tqdm(x, total=total_lines, desc="Encoding")
        except ImportError:
            print("tqdm not installed, disabling progress bar")
            iterator_wrapper = lambda x: x
    else:
        iterator_wrapper = lambda x: x

    # Process
    with open(input_path, 'r') as f:
        for i, line in iterator_wrapper(enumerate(f)):
            if limit and i >= limit:
                break

            item = json.loads(line)

            # Encode board compactly (with move metadata)
            board = chess.Board(item['fen'])
            is_capture = item.get('is_capture', False)
            is_check = item.get('is_check', False)
            boards[i] = np.frombuffer(encode_board_compact(board, is_capture, is_check), dtype=np.uint8)

            # Move labels
            from_sq, to_sq, promo = uci_to_labels(item['best_move'])
            from_sqs[i] = from_sq
            to_sqs[i] = to_sq
            promos[i] = promo

            # Metadata
            scores[i] = item.get('score', 0.0)
            phases[i] = get_phase(item.get('ply', 30))

    elapsed = time.time() - start
    print(f"Processed {total_lines:,} examples in {elapsed:.1f}s ({total_lines/elapsed:.0f}/s)")

    # Convert to tensors and save
    print("Saving...")
    data = {
        'boards': torch.from_numpy(boards),           # (N, 34) uint8
        'from_sq': torch.from_numpy(from_sqs),        # (N,) int16
        'to_sq': torch.from_numpy(to_sqs),            # (N,) int16
        'promo': torch.from_numpy(promos),            # (N,) int8
        'score': torch.from_numpy(scores),            # (N,) float32
        'phase': torch.from_numpy(phases),            # (N,) int8
        'format_version': 2,                          # Compact format (v2 = 34 bytes with capture/check)
    }

    torch.save(data, output_path)

    # Report
    size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"Done! Output: {output_path}")
    print(f"  Size: {size_mb:.1f} MB")
    print(f"  Positions: {total_lines:,}")
    print(f"  Bytes/position: {Path(output_path).stat().st_size / total_lines:.1f}")


def main():
    parser = argparse.ArgumentParser(description='Preprocess JSONL to compact binary format')
    parser.add_argument('--input', '-i', type=str, required=True, help='Input JSONL file')
    parser.add_argument('--output', '-o', type=str, required=True, help='Output .pt file')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of examples')
    parser.add_argument('--show-progress', action='store_true', help='Show progress bar')
    args = parser.parse_args()

    preprocess(args.input, args.output, args.limit, args.show_progress)


if __name__ == '__main__':
    main()

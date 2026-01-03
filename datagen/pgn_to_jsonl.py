"""
Convert PGN to JSONL with actual human moves for imitation learning.

Extracts every position and the move actually played. Much faster than
Stockfish labeling (no engine needed) and captures real human style.

Usage:
    python -m datagen.pgn_to_jsonl --pgn data/elite.pgn --output data/elite_human.jsonl

    # With Elo filter:
    python -m datagen.pgn_to_jsonl --pgn data/elite.pgn --output data/elite_human.jsonl --min-elo 2400
"""

import argparse
import json
import os
import sys
import time
import chess
import chess.pgn
from typing import Optional


def extract_moves_from_pgn(
    pgn_path: str,
    output_path: str,
    limit: Optional[int] = None,
    min_ply: int = 1,
    min_elo: int = 0,
):
    """
    Extract all positions and the moves actually played from a PGN file.

    Args:
        pgn_path: Path to PGN file
        output_path: Output JSONL path
        limit: Maximum number of positions to extract (None = all)
        min_ply: Minimum ply to start extracting from (skip opening book moves)
        min_elo: Minimum Elo of both players (0 = no filter)
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    game_id = 0
    positions_written = 0
    games_skipped_elo = 0

    print(f"Extracting human moves from {pgn_path}...")
    print(f"  Min ply: {min_ply}, Min Elo: {min_elo}")
    start_time = time.time()

    with open(pgn_path, 'r', errors='ignore') as pgn_file, \
         open(output_path, 'w') as out_file:

        while True:
            if limit and positions_written >= limit:
                break

            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break  # End of file

            game_id += 1

            # Extract Elo from headers
            try:
                white_elo = int(game.headers.get('WhiteElo', 0))
                black_elo = int(game.headers.get('BlackElo', 0))
            except (ValueError, TypeError):
                white_elo, black_elo = 0, 0

            # Optional Elo filter
            if min_elo > 0:
                if white_elo < min_elo or black_elo < min_elo:
                    games_skipped_elo += 1
                    continue

            board = chess.Board()
            ply = 0

            for move in game.mainline_moves():
                ply += 1

                # Record position BEFORE the move, and the move played
                if ply >= min_ply and not board.is_game_over():
                    fen = board.fen()
                    move_uci = move.uci()

                    # Elo of the player making this move (odd ply = white, even = black)
                    elo = white_elo if (ply % 2 == 1) else black_elo

                    record = {
                        'fen': fen,
                        'best_move': move_uci,  # Same key as stockfish_label.py for compatibility
                        'elo': elo,
                        'ply': ply,
                        'game_id': game_id,
                        'is_capture': board.is_capture(move),
                        'is_check': board.gives_check(move),
                    }

                    out_file.write(json.dumps(record) + '\n')
                    positions_written += 1

                    if limit and positions_written >= limit:
                        break

                # Now make the move
                board.push(move)

            # Progress
            if game_id % 1000 == 0:
                elapsed = time.time() - start_time
                rate = positions_written / elapsed if elapsed > 0 else 0
                print(f"  Games: {game_id:,} | Positions: {positions_written:,} | Rate: {rate:.0f} pos/s")

    elapsed = time.time() - start_time
    size_mb = os.path.getsize(output_path) / (1024 * 1024)

    print(f"\nExtracted {positions_written:,} positions from {game_id:,} games in {elapsed:.1f}s")
    if games_skipped_elo > 0:
        print(f"  Skipped {games_skipped_elo:,} games below Elo {min_elo}")
    print(f"Saved to {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Extract human moves from PGN")
    parser.add_argument("--pgn", type=str, required=True, help="Path to PGN file")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file path")
    parser.add_argument("--limit", type=int, default=None, help="Max positions to extract")
    parser.add_argument("--min-ply", type=int, default=6, help="Minimum ply to sample from")
    parser.add_argument("--min-elo", type=int, default=0, help="Minimum Elo filter (both players)")

    args = parser.parse_args()

    if not os.path.exists(args.pgn):
        print(f"ERROR: PGN file not found: {args.pgn}")
        sys.exit(1)

    extract_moves_from_pgn(
        args.pgn,
        args.output,
        limit=args.limit,
        min_ply=args.min_ply,
        min_elo=args.min_elo,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()

"""
Label positions with Stockfish best move + eval.

Takes positions from PGN, asks Stockfish for the best move at each position.
Slow (engine analysis) but gives "optimal" moves rather than human moves.

Usage:
    python datagen/stockfish_label.py --pgn data/elite.pgn --depth 12 --output data/elite_stockfish.jsonl

    # For testing:
    python datagen/stockfish_label.py --pgn data/elite.pgn --depth 8 --output data/test.jsonl --limit 1000
"""

import argparse
import json
import os
import sys
import time
import chess
import chess.pgn
import chess.engine
from multiprocessing import Pool, cpu_count
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import queue
import threading

# Default stockfish path (Windows)
STOCKFISH_PATH = os.path.join(os.path.dirname(__file__), "..", "stockfish", "stockfish-windows-x86-64-avx2.exe")


@dataclass
class Position:
    """A position to be labeled."""
    fen: str
    ply: int
    game_id: int


def extract_positions_from_pgn(pgn_path: str, limit: Optional[int] = None, min_ply: int = 1) -> List[Position]:
    """
    Extract all positions from a PGN file.

    Args:
        pgn_path: Path to PGN file
        limit: Maximum number of positions to extract (None = all)
        min_ply: Minimum ply to start extracting from (skip very early moves)

    Returns:
        List of Position objects with FEN, ply, and game_id
    """
    positions = []
    game_id = 0

    print(f"Extracting positions from {pgn_path}...")
    start_time = time.time()

    with open(pgn_path, 'r', errors='ignore') as pgn_file:
        while True:
            if limit and len(positions) >= limit:
                break

            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break  # End of file

            game_id += 1
            board = game.board()
            ply = 0

            for move in game.mainline_moves():
                ply += 1
                board.push(move)

                # Skip very early positions and terminal positions
                if ply >= min_ply and not board.is_game_over() and list(board.legal_moves):
                    positions.append(Position(
                        fen=board.fen(),
                        ply=ply,
                        game_id=game_id
                    ))

                    if limit and len(positions) >= limit:
                        break

            # Progress
            if game_id % 1000 == 0:
                elapsed = time.time() - start_time
                rate = len(positions) / elapsed if elapsed > 0 else 0
                print(f"  Games: {game_id:,} | Positions: {len(positions):,} | Rate: {rate:.0f} pos/s")

    elapsed = time.time() - start_time
    print(f"Extracted {len(positions):,} positions from {game_id:,} games in {elapsed:.1f}s")

    return positions


def analyze_chunk(args: Tuple[List[Position], str, int]) -> List[Dict]:
    """
    Analyze a chunk of positions with Stockfish.

    This function runs in a separate process.
    """
    positions, stockfish_path, depth = args
    results = []

    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
        engine.configure({"Threads": 1, "Hash": 16})

        for pos in positions:
            try:
                board = chess.Board(pos.fen)
                result = engine.analyse(board, chess.engine.Limit(depth=depth))

                if result.get('pv'):
                    best_move = result['pv'][0]
                    score = result['score'].relative

                    # Normalize score to [-1, 1]
                    if score.is_mate():
                        norm_score = 1.0 if score.mate() > 0 else -1.0
                    else:
                        cp = score.score() if score.score() else 0
                        norm_score = max(min(cp / 1000.0, 1.0), -1.0)

                    results.append({
                        'fen': pos.fen,
                        'best_move': best_move.uci(),
                        'score': round(norm_score, 4),
                        'ply': pos.ply,
                        'game_id': pos.game_id,
                        'is_capture': board.is_capture(best_move),
                        'is_check': board.gives_check(best_move),
                    })
            except Exception as e:
                # Skip problematic positions
                pass

        engine.quit()
    except Exception as e:
        print(f"Worker error: {e}")

    return results


def label_positions_parallel(
    positions: List[Position],
    stockfish_path: str,
    depth: int = 8,
    workers: int = None,
    chunk_size: int = 500
) -> List[Dict]:
    """
    Label positions with Stockfish using parallel workers.

    Args:
        positions: List of positions to label
        stockfish_path: Path to Stockfish executable
        depth: Analysis depth
        workers: Number of parallel workers (default: CPU count)
        chunk_size: Positions per chunk (balance overhead vs memory)

    Returns:
        List of labeled position dicts
    """
    if workers is None:
        workers = min(cpu_count(), 16)  # Cap at 16 to avoid overwhelming system

    # Split into chunks
    chunks = [positions[i:i+chunk_size] for i in range(0, len(positions), chunk_size)]
    chunk_args = [(chunk, stockfish_path, depth) for chunk in chunks]

    print(f"Labeling {len(positions):,} positions with {workers} workers ({len(chunks)} chunks)...")
    start_time = time.time()

    results = []
    completed = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(analyze_chunk, args): i for i, args in enumerate(chunk_args)}

        for future in as_completed(futures):
            try:
                chunk_results = future.result()
                results.extend(chunk_results)
                completed += 1

                # Progress update
                if completed % 10 == 0 or completed == len(chunks):
                    elapsed = time.time() - start_time
                    rate = len(results) / elapsed if elapsed > 0 else 0
                    eta = (len(positions) - len(results)) / rate if rate > 0 else 0
                    print(f"  Progress: {completed}/{len(chunks)} chunks | {len(results):,} labeled | "
                          f"{rate:.1f} pos/s | ETA: {eta/3600:.1f}h")
            except Exception as e:
                print(f"Chunk failed: {e}")

    elapsed = time.time() - start_time
    print(f"Labeled {len(results):,} positions in {elapsed:.1f}s ({len(results)/elapsed:.1f} pos/s)")

    return results


def save_results(results: List[Dict], output_path: str):
    """Save results to JSONL file."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with open(output_path, 'w') as f:
        for item in results:
            f.write(json.dumps(item) + '\n')

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Saved {len(results):,} positions to {output_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Label PGN positions with Stockfish")
    parser.add_argument("--pgn", type=str, required=True, help="Path to PGN file")
    parser.add_argument("--depth", type=int, default=8, help="Stockfish analysis depth")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file path")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers")
    parser.add_argument("--limit", type=int, default=None, help="Max positions to extract (for testing)")
    parser.add_argument("--stockfish", type=str, default=None, help="Path to Stockfish executable")
    parser.add_argument("--min-ply", type=int, default=6, help="Minimum ply to sample from")
    parser.add_argument("--chunk-size", type=int, default=500, help="Positions per worker chunk")

    args = parser.parse_args()

    # Find stockfish
    stockfish_path = args.stockfish or STOCKFISH_PATH
    if not os.path.exists(stockfish_path):
        # Try to find it
        alt_paths = [
            "stockfish/stockfish-windows-x86-64-avx2.exe",
            "stockfish/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
        ]
        for path in alt_paths:
            if os.path.exists(path):
                stockfish_path = path
                break
        else:
            print(f"ERROR: Stockfish not found at {stockfish_path}")
            print("Please specify with --stockfish <path>")
            sys.exit(1)

    print(f"Using Stockfish: {stockfish_path}")
    print(f"Analysis depth: {args.depth}")
    print(f"Workers: {args.workers or cpu_count()}")

    # Extract positions
    positions = extract_positions_from_pgn(args.pgn, limit=args.limit, min_ply=args.min_ply)

    if not positions:
        print("No positions extracted!")
        sys.exit(1)

    # Label with Stockfish
    results = label_positions_parallel(
        positions,
        stockfish_path,
        depth=args.depth,
        workers=args.workers,
        chunk_size=args.chunk_size
    )

    # Save
    save_results(results, args.output)

    print("\nDone!")


if __name__ == "__main__":
    main()

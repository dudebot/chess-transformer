"""
Split JSONL into train/val sets by game_id.

Splitting by game (not position) prevents data leakage from seeing
similar positions from the same game in both sets.

Usage:
    python datagen/split_jsonl.py --input data/elite_human.jsonl --val-ratio 0.05

    # Outputs:
    #   data/elite_human_train.jsonl
    #   data/elite_human_val.jsonl
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict


def split_by_game(input_path: str, val_ratio: float = 0.05, seed: int = 42):
    """
    Split JSONL by game_id into train and val sets.

    Args:
        input_path: Path to input JSONL
        val_ratio: Fraction of games to hold out (default 5%)
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    # Group positions by game_id
    print(f"Loading {input_path}...")
    games = defaultdict(list)

    with open(input_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            game_id = item.get('game_id', 0)
            games[game_id].append(item)

    print(f"Found {len(games):,} games, {sum(len(g) for g in games.values()):,} positions")

    # Shuffle game IDs and split
    game_ids = list(games.keys())
    random.shuffle(game_ids)

    n_val_games = max(1, int(len(game_ids) * val_ratio))
    val_game_ids = set(game_ids[:n_val_games])
    train_game_ids = set(game_ids[n_val_games:])

    # Collect positions
    train_positions = []
    val_positions = []

    for gid in train_game_ids:
        train_positions.extend(games[gid])
    for gid in val_game_ids:
        val_positions.extend(games[gid])

    # Shuffle positions within each set
    random.shuffle(train_positions)
    random.shuffle(val_positions)

    print(f"Train: {len(train_game_ids):,} games, {len(train_positions):,} positions")
    print(f"Val:   {len(val_game_ids):,} games, {len(val_positions):,} positions")

    # Write output files
    input_path = Path(input_path)
    train_path = input_path.parent / f"{input_path.stem}_train.jsonl"
    val_path = input_path.parent / f"{input_path.stem}_val.jsonl"

    with open(train_path, 'w') as f:
        for item in train_positions:
            f.write(json.dumps(item) + '\n')
    print(f"Wrote {train_path}")

    with open(val_path, 'w') as f:
        for item in val_positions:
            f.write(json.dumps(item) + '\n')
    print(f"Wrote {val_path}")


def main():
    parser = argparse.ArgumentParser(description="Split JSONL by game_id")
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Validation ratio (default 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    split_by_game(args.input, args.val_ratio, args.seed)
    print("\nDone!")


if __name__ == "__main__":
    main()

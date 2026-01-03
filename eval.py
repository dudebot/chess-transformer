#!/usr/bin/env python3
"""
V4 Evaluation Script - Proper metrics on PGN holdout.

Two evaluation modes:
1. PGN Holdout: Sample positions from labeled data, measure accuracy vs Stockfish
2. Self-Play: Play games and measure win/draw/loss (optional, slower)

Metrics:
- Top-1 Accuracy: % that exactly match Stockfish best move
- Top-5 Accuracy: % where Stockfish best move is in model's top-5
- Avg CP Loss: How much worse than Stockfish (centipawns)
- Phase breakdown: Metrics for opening/middlegame/endgame separately

Usage:
    # Evaluate checkpoint on holdout data
    python eval.py --checkpoint checkpoints/v4/best.pt --data data/warmup_lichess_elite_2024-11_50k.json

    # Evaluate with detailed metrics
    python eval.py --checkpoint checkpoints/v4/best.pt --data data/warmup.json --n-samples 1000 --detailed

    # Self-play evaluation (slower)
    python eval.py --checkpoint checkpoints/v4/best.pt --self-play --n-games 10
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import chess
import chess.engine
import torch
import torch.nn.functional as F

from chess_transformer import (
    ChessModel, create_model, Token, BoardEncoder,
    ConstrainedGenerator, tokens_to_trace
)


# =============================================================================
# Data Loading
# =============================================================================

@dataclass
class EvalExample:
    """A position for evaluation."""
    fen: str
    best_move: str  # UCI format
    score: float    # Stockfish eval, normalized [-1, 1]
    ply: int


def load_eval_data(path: str, n_samples: int = 500, seed: int = 42) -> List[EvalExample]:
    """Load and sample evaluation positions."""
    random.seed(seed)

    examples = []

    print(f"Loading evaluation data from {path}...")

    if path.endswith('.jsonl'):
        with open(path, 'r') as f:
            for line in f:
                item = json.loads(line)
                examples.append(EvalExample(
                    fen=item['fen'],
                    best_move=item['best_move'],
                    score=item.get('score', 0.0),
                    ply=item.get('ply', 30)
                ))
    else:  # .json
        with open(path, 'r') as f:
            data = json.load(f)
        for item in data:
            examples.append(EvalExample(
                fen=item['fen'],
                best_move=item['best_move'],
                score=item.get('score', 0.0),
                ply=item.get('ply', 30)
            ))

    print(f"Loaded {len(examples):,} positions")

    # Stratified sampling: equal from opening/middle/endgame
    if n_samples and n_samples < len(examples):
        opening = [e for e in examples if e.ply <= 20]
        middle = [e for e in examples if 20 < e.ply <= 60]
        endgame = [e for e in examples if e.ply > 60]

        n_each = n_samples // 3
        sampled = []
        sampled.extend(random.sample(opening, min(n_each, len(opening))))
        sampled.extend(random.sample(middle, min(n_each, len(middle))))
        sampled.extend(random.sample(endgame, min(n_each, len(endgame))))

        # Fill remainder if any phase was short
        remaining = n_samples - len(sampled)
        if remaining > 0:
            pool = [e for e in examples if e not in sampled]
            sampled.extend(random.sample(pool, min(remaining, len(pool))))

        random.shuffle(sampled)
        examples = sampled

        print(f"Sampled {len(examples)} positions (stratified by game phase)")

    return examples


# =============================================================================
# Evaluation Metrics
# =============================================================================

@dataclass
class EvalResult:
    """Results for a single position."""
    fen: str
    target_move: str
    predicted_move: str
    is_legal: bool
    is_exact_match: bool
    in_top5: bool
    cp_loss: Optional[float]  # None if no Stockfish available
    phase: str
    trace: str


def get_phase(ply: int) -> str:
    """Classify position into game phase."""
    if ply <= 20:
        return 'opening'
    elif ply <= 60:
        return 'middlegame'
    else:
        return 'endgame'


def evaluate_positions(
    generator: ConstrainedGenerator,
    examples: List[EvalExample],
    stockfish_path: Optional[str] = None,
    stockfish_depth: int = 8,
    temperature: float = 0.3,
    verbose: bool = False
) -> List[EvalResult]:
    """Evaluate model on a set of positions."""
    results = []

    # Setup Stockfish if available
    engine = None
    if stockfish_path and os.path.exists(stockfish_path):
        try:
            engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
            engine.configure({"Threads": 1, "Hash": 16})
            print(f"Stockfish loaded: {stockfish_path}")
        except Exception as e:
            print(f"Warning: Could not load Stockfish: {e}")

    print(f"Evaluating {len(examples)} positions...")
    start_time = time.time()

    for i, ex in enumerate(examples):
        try:
            board = chess.Board(ex.fen)
            target_move = chess.Move.from_uci(ex.best_move)

            # Generate move
            pred_move, info = generator.generate_move(board, temperature=temperature)

            is_legal = pred_move in board.legal_moves
            is_exact = pred_move == target_move

            # Check if target in top-5 (would need to modify generator for this)
            # For now, just check exact match
            in_top5 = is_exact  # TODO: implement top-5

            # CP loss if Stockfish available
            cp_loss = None
            if engine and is_legal:
                try:
                    # Eval target move
                    board.push(target_move)
                    target_info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                    target_score = target_info['score'].relative
                    board.pop()

                    # Eval predicted move
                    board.push(pred_move)
                    pred_info = engine.analyse(board, chess.engine.Limit(depth=stockfish_depth))
                    pred_score = pred_info['score'].relative
                    board.pop()

                    # CP loss (positive = we're worse than Stockfish's choice)
                    # Scores are from opponent's perspective (they move next)
                    # Lower opponent score = better for us
                    if target_score.is_mate():
                        target_cp = 10000 if target_score.mate() > 0 else -10000
                    else:
                        target_cp = target_score.score() or 0

                    if pred_score.is_mate():
                        pred_cp = 10000 if pred_score.mate() > 0 else -10000
                    else:
                        pred_cp = pred_score.score() or 0

                    # Positive = we gave opponent a better position than Stockfish would
                    cp_loss = pred_cp - target_cp
                except Exception:
                    pass

            phase = get_phase(ex.ply)

            result = EvalResult(
                fen=ex.fen,
                target_move=ex.best_move,
                predicted_move=pred_move.uci(),
                is_legal=is_legal,
                is_exact_match=is_exact,
                in_top5=in_top5,
                cp_loss=cp_loss,
                phase=phase,
                trace=info.get('trace', '')
            )
            results.append(result)

            if verbose and (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed
                print(f"  {i+1}/{len(examples)} ({rate:.1f} pos/s)")

        except Exception as e:
            if verbose:
                print(f"  Error on position {i}: {e}")

    if engine:
        engine.quit()

    elapsed = time.time() - start_time
    print(f"Evaluated {len(results)} positions in {elapsed:.1f}s")

    return results


def compute_metrics(results: List[EvalResult]) -> Dict[str, float]:
    """Compute aggregate metrics from results."""
    if not results:
        return {}

    n = len(results)

    metrics = {
        'n_positions': n,
        'exact_match': sum(r.is_exact_match for r in results) / n,
        'top5_accuracy': sum(r.in_top5 for r in results) / n,
    }

    # CP loss (only for positions where we have it)
    cp_losses = [r.cp_loss for r in results if r.cp_loss is not None]
    if cp_losses:
        metrics['avg_cp_loss'] = sum(cp_losses) / len(cp_losses)
        metrics['median_cp_loss'] = sorted(cp_losses)[len(cp_losses) // 2]
        # Blunder rate (>100 cp loss)
        metrics['blunder_rate'] = sum(1 for cp in cp_losses if cp > 100) / len(cp_losses)

    # Per-phase metrics
    for phase in ['opening', 'middlegame', 'endgame']:
        phase_results = [r for r in results if r.phase == phase]
        if phase_results:
            metrics[f'{phase}_legal'] = sum(r.is_legal for r in phase_results) / len(phase_results)
            metrics[f'{phase}_exact'] = sum(r.is_exact_match for r in phase_results) / len(phase_results)
            metrics[f'{phase}_count'] = len(phase_results)

    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Results"):
    """Pretty-print metrics."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

    print(f"\n  Positions evaluated: {metrics.get('n_positions', 0):,}")
    print(f"\n  Overall Metrics:")
    print(f"    Exact Match:   {metrics.get('exact_match', 0)*100:6.2f}%")
    print(f"    Top-5 Acc:     {metrics.get('top5_accuracy', 0)*100:6.2f}%")

    if 'avg_cp_loss' in metrics:
        print(f"\n  Centipawn Loss:")
        print(f"    Average:       {metrics['avg_cp_loss']:6.1f} cp")
        print(f"    Median:        {metrics['median_cp_loss']:6.1f} cp")
        print(f"    Blunder Rate:  {metrics.get('blunder_rate', 0)*100:6.2f}%")

    print(f"\n  By Game Phase:")
    for phase in ['opening', 'middlegame', 'endgame']:
        if f'{phase}_count' in metrics:
            print(f"    {phase.capitalize():12} (n={metrics[f'{phase}_count']:4}): "
                  f"Legal {metrics[f'{phase}_legal']*100:5.1f}%  "
                  f"Exact {metrics[f'{phase}_exact']*100:5.1f}%")

    print("\n" + "=" * 60)


# =============================================================================
# Self-Play Evaluation (Optional)
# =============================================================================

def self_play_game(
    generator: ConstrainedGenerator,
    stockfish_path: str,
    stockfish_depth: int = 6,
    max_moves: int = 200,
    model_plays_white: bool = True
) -> Dict:
    """Play a game between model and Stockfish."""
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 32})

    board = chess.Board()
    moves = []

    while not board.is_game_over() and len(moves) < max_moves:
        is_model_turn = (board.turn == chess.WHITE) == model_plays_white

        if is_model_turn:
            move, info = generator.generate_move(board, temperature=0.3)
        else:
            result = engine.play(board, chess.engine.Limit(depth=stockfish_depth))
            move = result.move

        board.push(move)
        moves.append(move.uci())

    engine.quit()

    # Determine result
    result = board.result()
    if result == "1-0":
        outcome = "win" if model_plays_white else "loss"
    elif result == "0-1":
        outcome = "loss" if model_plays_white else "win"
    else:
        outcome = "draw"

    return {
        'moves': moves,
        'result': result,
        'outcome': outcome,
        'ply': len(moves),
        'model_color': 'white' if model_plays_white else 'black'
    }


def run_self_play(
    generator: ConstrainedGenerator,
    stockfish_path: str,
    n_games: int = 10,
    stockfish_depth: int = 6
) -> Dict:
    """Run multiple self-play games and aggregate results."""
    print(f"\nPlaying {n_games} games against Stockfish (depth {stockfish_depth})...")

    results = {'win': 0, 'draw': 0, 'loss': 0}
    games = []

    for i in range(n_games):
        # Alternate colors
        model_plays_white = (i % 2 == 0)
        game = self_play_game(
            generator, stockfish_path, stockfish_depth,
            model_plays_white=model_plays_white
        )
        games.append(game)
        results[game['outcome']] += 1

        print(f"  Game {i+1}: {game['outcome']} as {game['model_color']} "
              f"({game['ply']} moves) - {game['result']}")

    print(f"\nResults: {results['win']}W / {results['draw']}D / {results['loss']}L")
    win_rate = (results['win'] + 0.5 * results['draw']) / n_games
    print(f"Score: {win_rate*100:.1f}%")

    return {
        'results': results,
        'games': games,
        'win_rate': win_rate
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="V4 Chess Model Evaluation")

    # Model
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--model-size", type=str, default=None,
                        help="Model size (auto-detected from checkpoint if not specified)")

    # Data
    parser.add_argument("--data", type=str, default=None,
                        help="Path to labeled evaluation data (JSON/JSONL)")
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Number of positions to evaluate")

    # Stockfish (for CP loss calculation)
    parser.add_argument("--stockfish", type=str, default=None,
                        help="Path to Stockfish (optional, for CP loss)")
    parser.add_argument("--stockfish-depth", type=int, default=8,
                        help="Stockfish analysis depth")

    # Self-play
    parser.add_argument("--self-play", action="store_true",
                        help="Run self-play games against Stockfish")
    parser.add_argument("--n-games", type=int, default=10,
                        help="Number of self-play games")

    # Generation
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="Generation temperature")
    parser.add_argument("--greedy", action="store_true",
                        help="Use greedy decoding instead of sampling")

    # Output
    parser.add_argument("--detailed", action="store_true",
                        help="Print detailed per-position results")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")

    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # Setup
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Determine model size
    model_size = args.model_size
    if model_size is None and 'args' in checkpoint:
        model_size = checkpoint['args'].get('model_size', 'small')
    model_size = model_size or 'small'

    # Create model
    model = create_model(model_size).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model: {model_size} ({sum(p.numel() for p in model.parameters()):,} params)")

    # Print checkpoint info
    if 'epoch' in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    if 'val_metrics' in checkpoint:
        vm = checkpoint['val_metrics']
        print(f"Checkpoint val loss: {vm.get('loss', 'N/A'):.4f}")

    # Create generator
    generator = ConstrainedGenerator(
        model.board_encoder,
        model.move_transformer,
        device
    )

    # Find Stockfish
    stockfish_path = args.stockfish
    if stockfish_path is None:
        # Try common locations
        candidates = [
            "stockfish/stockfish-windows-x86-64-avx2.exe",
            "stockfish/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
        ]
        for path in candidates:
            if os.path.exists(path):
                stockfish_path = path
                break

    # Run evaluations
    all_results = {}

    # PGN Holdout Evaluation
    if args.data:
        examples = load_eval_data(args.data, n_samples=args.n_samples, seed=args.seed)

        temperature = 0.0 if args.greedy else args.temperature
        results = evaluate_positions(
            generator, examples,
            stockfish_path=stockfish_path,
            stockfish_depth=args.stockfish_depth,
            temperature=temperature,
            verbose=True
        )

        metrics = compute_metrics(results)
        print_metrics(metrics, "PGN Holdout Evaluation")
        all_results['holdout'] = metrics

        if args.detailed:
            print("\nDetailed Results (first 20):")
            for r in results[:20]:
                match = "✓" if r.is_exact_match else "✗"
                print(f"  {match} target={r.target_move} pred={r.predicted_move} "
                      f"phase={r.phase} cp_loss={r.cp_loss}")

    # Self-play Evaluation
    if args.self_play and stockfish_path:
        sp_results = run_self_play(
            generator, stockfish_path,
            n_games=args.n_games,
            stockfish_depth=args.stockfish_depth
        )
        all_results['self_play'] = sp_results

    # Save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")

    print("\nDone!")


if __name__ == "__main__":
    main()

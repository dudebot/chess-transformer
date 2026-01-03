#!/usr/bin/env python3
"""
Diagnose ELO Gap - Analyze why high exact-match doesn't translate to wins.

This script focuses on TAIL RISK: the catastrophic moves that lose games,
not average accuracy which can mask 1-2 blunders per game.

Metrics computed:
1. Blunder Rate: % of moves with eval drop > 100cp (1 pawn)
2. Worst-5% Tail: Average eval drop in worst 5% of moves
3. Phase Breakdown: Blunder rate by opening/middlegame/endgame
4. Greedy vs Sampling: Compare temp=0 vs temp=0.3

Usage:
    python diagnose.py --checkpoint best.pt --games 20
    python diagnose.py --checkpoint best.pt --games 20 --verbose
    python diagnose.py --checkpoint best.pt --compare-temps  # greedy vs sampling
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import torch
import chess
import chess.engine


@dataclass
class MoveAnalysis:
    """Analysis of a single move."""
    ply: int
    uci: str
    eval_before: float  # in centipawns (from model's perspective)
    eval_after: float   # in centipawns (from model's perspective)
    eval_delta: float   # negative = blunder
    phase: str
    is_fallback: bool
    is_blunder: bool    # delta < -100cp


@dataclass
class GameAnalysis:
    """Analysis of a full game."""
    game_num: int
    model_color: str
    result: str
    outcome: str  # "win", "loss", "draw"
    moves: List[MoveAnalysis] = field(default_factory=list)

    @property
    def model_moves(self) -> List[MoveAnalysis]:
        return self.moves  # all moves in self.moves are model moves

    @property
    def blunder_count(self) -> int:
        return sum(1 for m in self.moves if m.is_blunder)

    @property
    def blunder_rate(self) -> float:
        if not self.moves:
            return 0.0
        return self.blunder_count / len(self.moves)

    @property
    def avg_eval_delta(self) -> float:
        if not self.moves:
            return 0.0
        return sum(m.eval_delta for m in self.moves) / len(self.moves)

    @property
    def worst_move(self) -> Optional[MoveAnalysis]:
        if not self.moves:
            return None
        return min(self.moves, key=lambda m: m.eval_delta)


def get_phase(ply: int) -> str:
    """Classify position into game phase."""
    if ply <= 20:
        return 'opening'
    elif ply <= 60:
        return 'middlegame'
    else:
        return 'endgame'


def eval_to_cp(score, perspective_white: bool) -> float:
    """Convert Stockfish score to centipawns from white's perspective."""
    if score.is_mate():
        mate_in = score.mate()
        # Positive mate = white mates, negative = black mates
        if mate_in > 0:
            return 10000 - mate_in  # closer mate = higher
        else:
            return -10000 - mate_in  # closer mate = more negative
    else:
        cp = score.score()
        return cp if cp is not None else 0


def load_model(model_path: str, device: torch.device):
    """Load model and generator."""
    from chess_transformer import create_model, ConstrainedGenerator

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Detect size from checkpoint
    first_conv_shape = state_dict.get('board_encoder.conv.0.weight', None)
    if first_conv_shape is not None:
        out_channels = first_conv_shape.shape[0]
        if out_channels <= 64:
            size = "small"
        elif out_channels <= 128:
            size = "medium"
        else:
            size = "large"
    else:
        size = "small"

    model = create_model(size).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    generator = ConstrainedGenerator(model.board_encoder, model.move_transformer, device)

    return model, generator


def analyze_game(
    generator,
    stockfish: chess.engine.SimpleEngine,
    model_is_white: bool,
    sf_depth_move: int = 1,  # Very weak opponent
    sf_depth_eval: int = 10,  # But accurate evaluation
    temperature: float = 0.3,
    greedy: bool = False,
    max_moves: int = 200,
    verbose: bool = False
) -> GameAnalysis:
    """Play and analyze a single game."""

    board = chess.Board()
    game = GameAnalysis(
        game_num=0,
        model_color='white' if model_is_white else 'black',
        result='*',
        outcome='unknown'
    )

    ply = 0

    while not board.is_game_over() and ply < max_moves:
        is_model_turn = (board.turn == chess.WHITE) == model_is_white

        if is_model_turn:
            # Evaluate BEFORE model's move (from model's perspective)
            info_before = stockfish.analyse(board, chess.engine.Limit(depth=sf_depth_eval))
            score_before = info_before['score'].white()
            cp_before = eval_to_cp(score_before, perspective_white=True)
            if not model_is_white:
                cp_before = -cp_before  # Flip to model's perspective

            # Model makes move
            with torch.no_grad():
                move, info = generator.generate_move(
                    board,
                    temperature=0.0 if greedy else temperature,
                    greedy=greedy
                )
            is_fallback = info.get('fallback', False)

            board.push(move)
            ply += 1

            # Evaluate AFTER model's move (from model's perspective)
            info_after = stockfish.analyse(board, chess.engine.Limit(depth=sf_depth_eval))
            score_after = info_after['score'].white()
            cp_after = eval_to_cp(score_after, perspective_white=True)
            if not model_is_white:
                cp_after = -cp_after  # Flip to model's perspective

            # Delta: positive = improved, negative = blundered
            eval_delta = cp_after - cp_before

            move_analysis = MoveAnalysis(
                ply=ply,
                uci=move.uci(),
                eval_before=cp_before,
                eval_after=cp_after,
                eval_delta=eval_delta,
                phase=get_phase(ply),
                is_fallback=is_fallback,
                is_blunder=eval_delta < -100  # Lost more than 1 pawn
            )
            game.moves.append(move_analysis)

            if verbose and move_analysis.is_blunder:
                print(f"  BLUNDER at ply {ply}: {move.uci()} (delta: {eval_delta:+.0f}cp)")

        else:
            # Opponent (weak Stockfish) makes move
            result = stockfish.play(board, chess.engine.Limit(depth=sf_depth_move))
            board.push(result.move)
            ply += 1

    # Determine outcome
    game.result = board.result() if board.is_game_over() else '1/2-1/2'

    if game.result == '1-0':
        game.outcome = 'win' if model_is_white else 'loss'
    elif game.result == '0-1':
        game.outcome = 'loss' if model_is_white else 'win'
    else:
        game.outcome = 'draw'

    return game


def compute_aggregate_stats(games: List[GameAnalysis]) -> Dict:
    """Compute aggregate statistics across all games."""

    all_moves = []
    for g in games:
        all_moves.extend(g.moves)

    if not all_moves:
        return {'error': 'No moves to analyze'}

    # Overall stats
    total_moves = len(all_moves)
    blunder_count = sum(1 for m in all_moves if m.is_blunder)
    blunder_rate = blunder_count / total_moves

    # Eval deltas (sorted for percentile calculation)
    deltas = sorted([m.eval_delta for m in all_moves])

    # Worst 5% tail
    n_worst = max(1, int(total_moves * 0.05))
    worst_5pct = deltas[:n_worst]
    avg_worst_5pct = sum(worst_5pct) / len(worst_5pct)

    # Phase breakdown
    phase_stats = {}
    for phase in ['opening', 'middlegame', 'endgame']:
        phase_moves = [m for m in all_moves if m.phase == phase]
        if phase_moves:
            phase_blunders = sum(1 for m in phase_moves if m.is_blunder)
            phase_stats[phase] = {
                'count': len(phase_moves),
                'blunder_count': phase_blunders,
                'blunder_rate': phase_blunders / len(phase_moves),
                'avg_delta': sum(m.eval_delta for m in phase_moves) / len(phase_moves)
            }

    # Win/loss/draw
    outcomes = {'win': 0, 'loss': 0, 'draw': 0}
    for g in games:
        outcomes[g.outcome] += 1

    win_rate = (outcomes['win'] + 0.5 * outcomes['draw']) / len(games)

    # Fallback rate
    fallback_count = sum(1 for m in all_moves if m.is_fallback)

    return {
        'games': len(games),
        'total_moves': total_moves,
        'outcomes': outcomes,
        'win_rate': win_rate,
        'blunder_count': blunder_count,
        'blunder_rate': blunder_rate,
        'blunders_per_game': blunder_count / len(games),
        'avg_eval_delta': sum(m.eval_delta for m in all_moves) / total_moves,
        'worst_5pct_avg': avg_worst_5pct,
        'worst_single_move': min(deltas),
        'phase_stats': phase_stats,
        'fallback_rate': fallback_count / total_moves
    }


def print_report(stats: Dict, title: str = "Diagnosis Report"):
    """Print a formatted report."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

    print(f"\n  Games played:        {stats['games']}")
    print(f"  Total model moves:   {stats['total_moves']}")
    print(f"  Outcomes:            {stats['outcomes']['win']}W / {stats['outcomes']['draw']}D / {stats['outcomes']['loss']}L")
    print(f"  Win rate:            {stats['win_rate']*100:.1f}%")

    print(f"\n  === BLUNDER ANALYSIS ===")
    print(f"  Blunder rate:        {stats['blunder_rate']*100:.2f}% ({stats['blunder_count']} blunders)")
    print(f"  Blunders per game:   {stats['blunders_per_game']:.2f}")
    print(f"  Avg eval delta:      {stats['avg_eval_delta']:+.1f} cp")
    print(f"  Worst 5% avg:        {stats['worst_5pct_avg']:+.1f} cp")
    print(f"  Worst single move:   {stats['worst_single_move']:+.1f} cp")

    print(f"\n  === PHASE BREAKDOWN ===")
    for phase in ['opening', 'middlegame', 'endgame']:
        if phase in stats['phase_stats']:
            ps = stats['phase_stats'][phase]
            print(f"  {phase.capitalize():12} (n={ps['count']:3}): "
                  f"Blunders {ps['blunder_rate']*100:5.1f}% | "
                  f"Avg delta {ps['avg_delta']:+6.1f} cp")

    print(f"\n  Fallback rate:       {stats['fallback_rate']*100:.1f}%")
    print("=" * 70)


def run_diagnosis(args):
    """Run the main diagnosis."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print(f"Loading model: {args.checkpoint}")
    model, generator = load_model(args.checkpoint, device)

    # Load Stockfish
    if not os.path.exists(args.stockfish):
        print(f"Error: Stockfish not found at {args.stockfish}")
        return 1

    stockfish = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    stockfish.configure({"Threads": 1, "Hash": 32})
    print(f"Stockfish loaded: {args.stockfish}")

    try:
        if args.compare_temps:
            # Compare greedy vs sampling
            print(f"\n{'='*70}")
            print(" COMPARING: Greedy (temp=0) vs Sampling (temp=0.3)")
            print(f"{'='*70}")

            for label, greedy, temp in [
                ("Greedy (temp=0)", True, 0.0),
                ("Sampling (temp=0.3)", False, 0.3),
                ("Sampling (temp=0.7)", False, 0.7),
            ]:
                print(f"\nRunning {args.games} games with {label}...")
                games = []

                for i in range(args.games):
                    model_is_white = (i % 2 == 0)
                    game = analyze_game(
                        generator, stockfish,
                        model_is_white=model_is_white,
                        sf_depth_move=args.opponent_depth,
                        sf_depth_eval=args.eval_depth,
                        temperature=temp,
                        greedy=greedy,
                        verbose=args.verbose
                    )
                    game.game_num = i + 1
                    games.append(game)

                    if args.verbose:
                        print(f"  Game {i+1}: {game.outcome} | "
                              f"Blunders: {game.blunder_count} | "
                              f"Worst: {game.worst_move.eval_delta if game.worst_move else 0:+.0f}cp")

                stats = compute_aggregate_stats(games)
                print_report(stats, title=label)

        else:
            # Standard diagnosis
            print(f"\nPlaying {args.games} games against Stockfish depth {args.opponent_depth}...")
            print(f"(Eval depth: {args.eval_depth})")

            games = []
            start_time = time.time()

            for i in range(args.games):
                model_is_white = (i % 2 == 0)
                game = analyze_game(
                    generator, stockfish,
                    model_is_white=model_is_white,
                    sf_depth_move=args.opponent_depth,
                    sf_depth_eval=args.eval_depth,
                    temperature=args.temperature,
                    greedy=args.greedy,
                    verbose=args.verbose
                )
                game.game_num = i + 1
                games.append(game)

                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed

                print(f"  Game {i+1}/{args.games}: {game.outcome:4} as {game.model_color:5} | "
                      f"Blunders: {game.blunder_count:2} | "
                      f"Worst: {game.worst_move.eval_delta if game.worst_move else 0:+5.0f}cp | "
                      f"({rate:.1f} games/min)")

            stats = compute_aggregate_stats(games)

            temp_label = "Greedy" if args.greedy else f"temp={args.temperature}"
            print_report(stats, title=f"Diagnosis Report ({temp_label})")

            # Interpretation
            print("\n  === INTERPRETATION ===")
            if stats['blunders_per_game'] >= 2:
                print("  WARNING: High blunder rate (>=2/game) - this explains low ELO")
                print("  Model makes good moves most of the time, but occasional")
                print("  catastrophic errors dominate game outcomes.")
            elif stats['blunders_per_game'] >= 1:
                print("  MODERATE: ~1 blunder per game - significant ELO impact")
                print("  Need to reduce blunder frequency to improve ELO.")
            else:
                print("  LOW: <1 blunder per game - blunders not the main issue")
                print("  Look at other factors: endgame technique, positional play.")

            if stats['phase_stats']:
                worst_phase = max(stats['phase_stats'].items(),
                                 key=lambda x: x[1]['blunder_rate'])
                if worst_phase[1]['blunder_rate'] > 0.05:
                    print(f"  WEAKNESS: {worst_phase[0]} phase has highest blunder rate "
                          f"({worst_phase[1]['blunder_rate']*100:.1f}%)")

            if stats['worst_5pct_avg'] < -300:
                print(f"  TAIL RISK: Worst 5% moves average {stats['worst_5pct_avg']:.0f}cp - ")
                print("  These extreme blunders are game-losing.")

            # Save detailed results
            if args.output:
                output = {
                    'stats': stats,
                    'games': [
                        {
                            'game_num': g.game_num,
                            'model_color': g.model_color,
                            'result': g.result,
                            'outcome': g.outcome,
                            'blunder_count': g.blunder_count,
                            'moves': [
                                {
                                    'ply': m.ply,
                                    'uci': m.uci,
                                    'eval_delta': m.eval_delta,
                                    'phase': m.phase,
                                    'is_blunder': m.is_blunder
                                }
                                for m in g.moves
                            ]
                        }
                        for g in games
                    ]
                }
                with open(args.output, 'w') as f:
                    json.dump(output, f, indent=2)
                print(f"\n  Detailed results saved to: {args.output}")

    finally:
        stockfish.quit()

    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose ELO gap by analyzing blunder patterns",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--games", type=int, default=20,
                        help="Number of games to play")
    parser.add_argument("--opponent-depth", type=int, default=1,
                        help="Stockfish depth for opponent moves (1 = very weak)")
    parser.add_argument("--eval-depth", type=int, default=10,
                        help="Stockfish depth for position evaluation")
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="Model temperature")
    parser.add_argument("--greedy", action="store_true",
                        help="Use greedy decoding (temp=0)")
    parser.add_argument("--compare-temps", action="store_true",
                        help="Compare greedy vs sampling modes")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print blunders as they happen")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save detailed results to JSON file")
    parser.add_argument("--stockfish", type=str,
                        default="stockfish",
                        help="Path to Stockfish executable")

    args = parser.parse_args()
    return run_diagnosis(args)


if __name__ == "__main__":
    sys.exit(main() or 0)

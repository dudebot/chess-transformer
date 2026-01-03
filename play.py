#!/usr/bin/env python3
"""
Play against or evaluate the chess model.

USAGE EXAMPLES:

  Interactive play (you vs model):
    python play.py                          # Play as white vs model
    python play.py --color black            # Play as black
    python play.py --greedy                 # Model uses deterministic moves
    python play.py --model models/v2_final.pt  # Use specific model

  Auto-play (model vs Stockfish):
    python play.py --auto                   # Model plays full game vs Stockfish
    python play.py --auto --games 10        # Play 10 games, report stats
    python play.py --auto --elo             # Estimate model's ELO rating

  Evaluation:
    python play.py --eval                   # Quick eval on random positions
    python play.py --eval --positions 100   # Eval on 100 positions

  Agent mode (for AI agents - no stdin, stateful via game files):
    python play.py --agent --game mygame --agent-move e2e4  # Start/continue game
    python play.py --agent --game mygame                    # Show current state
    python play.py --agent --game mygame --reset            # Reset game to start

INTERACTIVE COMMANDS:
    e2e4, g1f3    - Make a move (UCI notation)
    quit, q       - Exit the game
    undo, u       - Take back last move(s)
    board, b      - Show the board
    moves, m      - List legal moves
    eval, e       - Evaluate position (requires Stockfish)
"""

import torch
import chess
import chess.engine
import argparse
import json
import os
import random
import sys
from datetime import datetime


def load_model(model_path: str, device: torch.device):
    """Load model. Auto-detects CNN vs transformer checkpoint format."""
    from chess_transformer import (BoardEncoder, LinearMoveHead, MODEL_CONFIGS,
                                   create_model, ConstrainedGenerator)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # CNN checkpoint (from train_cnn.py)
    if 'encoder_state_dict' in checkpoint:
        args = checkpoint.get('args', {})
        model_size = args.get('model_size', 'small')
        cfg = MODEL_CONFIGS.get(model_size, MODEL_CONFIGS['small'])

        encoder = BoardEncoder(
            d_model=cfg['d_model'],
            channels=cfg['cnn_channels'],
            output_dim=512
        ).to(device)
        head = LinearMoveHead(board_dim=512, hidden_dim=cfg['d_model']).to(device)

        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        head.load_state_dict(checkpoint['head_state_dict'])
        encoder.eval()
        head.eval()
        print(f"Loaded CNN model ({model_size})")
        return (encoder, head), CNNGenerator(encoder, head, device)

    # Transformer checkpoint
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    first_conv = state_dict.get('board_encoder.conv.0.weight')
    size = "small" if first_conv is None or first_conv.shape[0] <= 64 else \
           "medium" if first_conv.shape[0] <= 128 else "large"

    model = create_model(size).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded transformer model ({size})")
    return model, ConstrainedGenerator(model.board_encoder, model.move_transformer, device)


class CNNGenerator:
    """Generator wrapper for CNN-only models with legality masking."""

    def __init__(self, encoder: 'BoardEncoder', head: 'LinearMoveHead', device: torch.device):
        self.encoder = encoder
        self.head = head
        self.device = device

    def generate_move(self, board: chess.Board, temperature: float = 1.0,
                      greedy: bool = True) -> tuple:
        """
        Generate a move using CNN with legality masking.

        Model outputs 4096 logits (64x64 from-to pairs).
        Mask to legal moves, sample, always promote to queen.
        """
        from chess_transformer import BoardEncoder
        import torch.nn.functional as F

        legal_moves = list(board.legal_moves)

        with torch.no_grad():
            board_tensor = BoardEncoder.board_to_tensor(board, self.device).unsqueeze(0)
            board_emb = self.encoder(board_tensor)
            logits = self.head(board_emb)[0]  # (4096,)

            # Build legal move mask
            legal_mask = torch.zeros(4096, dtype=torch.bool, device=self.device)
            for m in legal_moves:
                idx = m.from_square * 64 + m.to_square
                legal_mask[idx] = True

            # Mask illegal moves
            logits[~legal_mask] = float('-inf')

            if greedy or temperature == 0:
                move_idx = logits.argmax().item()
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                move_idx = torch.multinomial(probs, 1).item()

            from_sq = move_idx // 64
            to_sq = move_idx % 64

            # Handle promotion (always queen)
            move = chess.Move(from_sq, to_sq)
            if move not in board.legal_moves:
                # Must be a promotion - add queen
                move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)

            # Build trace (UCI format)
            trace = move.uci()
            return move, {'fallback': False, 'trace': trace}


def get_model_move(generator, board, temperature, greedy):
    """Get a move from the model."""
    with torch.no_grad():
        move, info = generator.generate_move(board, temperature=temperature, greedy=greedy)
    return move, info


# =============================================================================
# Game State Persistence (for agent mode)
# =============================================================================

GAMES_DIR = "games"


def load_game_state(game_name: str) -> dict:
    """Load game state from file."""
    os.makedirs(GAMES_DIR, exist_ok=True)
    game_file = os.path.join(GAMES_DIR, f"{game_name}.json")

    if os.path.exists(game_file):
        with open(game_file, 'r') as f:
            return json.load(f)

    # New game
    return {
        "name": game_name,
        "moves": [],
        "created": datetime.now().isoformat(),
        "updated": datetime.now().isoformat(),
    }


def save_game_state(game_name: str, state: dict):
    """Save game state to file."""
    os.makedirs(GAMES_DIR, exist_ok=True)
    game_file = os.path.join(GAMES_DIR, f"{game_name}.json")
    state["updated"] = datetime.now().isoformat()
    with open(game_file, 'w') as f:
        json.dump(state, f, indent=2)


def reconstruct_board(moves: list) -> chess.Board:
    """Reconstruct board from move list."""
    board = chess.Board()
    for move_uci in moves:
        move = chess.Move.from_uci(move_uci)
        board.push(move)
    return board


def play_interactive(args, generator, stockfish):
    """Interactive play mode - human vs model."""
    human_color = chess.WHITE if args.color == "white" else chess.BLACK
    temperature = 0.0 if args.greedy else args.temperature

    print("\n" + "="*50)
    print(f"CHESS: You ({args.color.upper()}) vs Model")
    print("="*50)
    print(f"Temperature: {temperature}")
    print("Commands: quit, undo, board, moves, eval")
    print("="*50 + "\n")

    board = chess.Board()
    move_history = []

    while not board.is_game_over():
        print(board)
        print()

        if board.turn == human_color:
            # Human's turn
            while True:
                try:
                    user_input = input("Your move: ").strip().lower()
                except EOFError:
                    print("\nGame ended (EOF)")
                    return

                if user_input in ('quit', 'q'):
                    print("Thanks for playing!")
                    return

                if user_input in ('undo', 'u'):
                    if len(move_history) >= 2:
                        board.pop()
                        board.pop()
                        move_history = move_history[:-2]
                        print("Undid last two moves")
                    elif len(move_history) == 1:
                        board.pop()
                        move_history = move_history[:-1]
                        print("Undid last move")
                    else:
                        print("No moves to undo")
                        continue
                    break

                if user_input in ('board', 'b'):
                    print(board)
                    continue

                if user_input in ('moves', 'm'):
                    moves = [m.uci() for m in board.legal_moves]
                    print(f"Legal moves ({len(moves)}): {', '.join(moves)}")
                    continue

                if user_input in ('eval', 'e'):
                    if stockfish:
                        info = stockfish.analyse(board, chess.engine.Limit(depth=15))
                        score = info['score'].relative
                        if score.is_mate():
                            print(f"Evaluation: Mate in {score.mate()}")
                        else:
                            print(f"Evaluation: {score.score()/100:+.2f} pawns")
                    else:
                        print("Stockfish not available")
                    continue

                try:
                    move = chess.Move.from_uci(user_input)
                    if move in board.legal_moves:
                        board.push(move)
                        move_history.append(move)
                        break
                    else:
                        print("Illegal move. Try 'moves' to see legal moves.")
                except:
                    print("Invalid format. Use UCI notation: e2e4, g1f3, e7e8q")

        else:
            # Model's turn
            print("Model thinking...")
            move, info = get_model_move(generator, board,
                                        0.0 if args.greedy else args.temperature,
                                        args.greedy)

            fallback = info.get('fallback', False)
            status = "FALLBACK" if fallback else "OK"
            print(f"Model plays: {move.uci()} [{status}]")
            # Show the reasoning trace for interpretability
            if not fallback and 'trace' in info:
                print(f"Trace: {info['trace']}")

            board.push(move)
            move_history.append(move)

        print()

    # Game over
    print(board)
    print("\n" + "="*50)
    result = board.result()
    if result == "1-0":
        winner = "White wins!"
    elif result == "0-1":
        winner = "Black wins!"
    else:
        winner = "Draw!"

    you_won = (result == "1-0" and human_color == chess.WHITE) or \
              (result == "0-1" and human_color == chess.BLACK)

    print(f"GAME OVER: {winner}")
    print(f"Result: {'You won!' if you_won else 'Model won!' if result != '1/2-1/2' else 'Draw!'}")
    print(f"Moves: {' '.join(m.uci() for m in move_history)}")
    print("="*50)


def play_auto(args, generator, stockfish):
    """Auto-play mode - model vs Stockfish."""
    if not stockfish:
        print("Error: Stockfish required for auto-play mode")
        return

    print(f"\n{'='*50}")
    print(f"AUTO-PLAY: Model vs Stockfish (depth {args.sf_depth})")
    print(f"Games: {args.games} | Model plays: {'both sides' if args.games > 1 else 'black'}")
    print(f"{'='*50}\n")

    results = {"model_wins": 0, "stockfish_wins": 0, "draws": 0}
    all_games = []

    for game_num in range(args.games):
        model_is_white = (game_num % 2 == 0)
        board = chess.Board()
        move_history = []
        model_fallbacks = 0
        model_moves = 0

        print(f"Game {game_num + 1}/{args.games}: Model is {'White' if model_is_white else 'Black'}")

        while not board.is_game_over() and len(move_history) < 200:
            is_model_turn = (board.turn == chess.WHITE) == model_is_white

            if is_model_turn:
                move, info = get_model_move(generator, board,
                                           0.0 if args.greedy else args.temperature,
                                           args.greedy)
                model_moves += 1
                if info.get('fallback', False):
                    model_fallbacks += 1
            else:
                result = stockfish.play(board, chess.engine.Limit(depth=args.sf_depth))
                move = result.move

            board.push(move)
            move_history.append(move)

        result = board.result()
        model_won = (result == "1-0" and model_is_white) or (result == "0-1" and not model_is_white)
        stockfish_won = (result == "1-0" and not model_is_white) or (result == "0-1" and model_is_white)

        if model_won:
            results["model_wins"] += 1
            outcome = "Model wins"
        elif stockfish_won:
            results["stockfish_wins"] += 1
            outcome = "Stockfish wins"
        else:
            results["draws"] += 1
            outcome = "Draw"

        fallback_rate = model_fallbacks / max(model_moves, 1) * 100
        print(f"  {outcome} in {len(move_history)} moves | Fallback rate: {fallback_rate:.0f}%")

        all_games.append({
            "result": result,
            "moves": len(move_history),
            "fallback_rate": fallback_rate,
            "model_color": "white" if model_is_white else "black",
            "pgn": " ".join(m.uci() for m in move_history)
        })

    # Summary
    print(f"\n{'='*50}")
    print("RESULTS SUMMARY")
    print(f"{'='*50}")
    print(f"Model wins:     {results['model_wins']}/{args.games}")
    print(f"Stockfish wins: {results['stockfish_wins']}/{args.games}")
    print(f"Draws:          {results['draws']}/{args.games}")

    avg_fallback = sum(g['fallback_rate'] for g in all_games) / len(all_games)
    print(f"Avg fallback:   {avg_fallback:.1f}%")

    if args.elo:
        # Rough ELO estimate based on performance vs Stockfish at given depth
        # Stockfish depth 1 ~ 1300 ELO, depth 5 ~ 2000, depth 10 ~ 2400
        sf_elo = 1300 + (args.sf_depth - 1) * 120  # rough approximation

        wins = results['model_wins']
        losses = results['stockfish_wins']
        draws = results['draws']
        total = wins + losses + draws

        if total > 0:
            score = (wins + 0.5 * draws) / total
            if score > 0 and score < 1:
                import math
                elo_diff = -400 * math.log10(1/score - 1)
                estimated_elo = sf_elo + elo_diff
                print(f"\nELO Estimate: ~{estimated_elo:.0f}")
                print(f"  (vs Stockfish depth {args.sf_depth} ~ {sf_elo} ELO)")
            elif score == 1:
                print(f"\nELO Estimate: >{sf_elo + 400} (won all games)")
            else:
                print(f"\nELO Estimate: <{sf_elo - 400} (lost all games)")

    return all_games


def run_eval(args, generator, stockfish):
    """Quick evaluation mode."""
    if not stockfish:
        print("Error: Stockfish required for evaluation")
        return

    print(f"\nEvaluating on {args.positions} random positions...")

    correct = 0
    non_fallback = 0

    for i in range(args.positions):
        # Generate random position
        board = chess.Board()
        n_moves = random.randint(5, 40)
        for _ in range(n_moves):
            if board.is_game_over():
                break
            moves = list(board.legal_moves)
            if moves:
                board.push(random.choice(moves))

        if board.is_game_over() or not list(board.legal_moves):
            continue

        # Get Stockfish's best move
        sf_result = stockfish.analyse(board, chess.engine.Limit(depth=12))
        sf_move = sf_result['pv'][0] if sf_result.get('pv') else None

        # Get model's move
        move, info = get_model_move(generator, board, args.temperature, args.greedy)

        if not info.get('fallback', False):
            non_fallback += 1
        if sf_move and move == sf_move:
            correct += 1

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{args.positions}...")

    print(f"\nResults:")
    print(f"  Non-fallback rate: {non_fallback}/{args.positions} ({100*non_fallback/args.positions:.1f}%)")
    print(f"  Exact match rate:  {correct}/{args.positions} ({100*correct/args.positions:.1f}%)")


def play_agent_mode(args, generator):
    """
    Agent mode - no stdin, stateful via game files.

    Uses --game to specify a named game that persists state to disk.
    Each call can optionally include --agent-move to make a move.
    """
    if not args.game:
        print("ERROR: --agent mode requires --game <name>")
        print("Example: python play.py --agent --game mygame --agent-move e2e4")
        return

    # Load or create game state
    state = load_game_state(args.game)

    # Handle reset
    if args.reset:
        state["moves"] = []
        save_game_state(args.game, state)
        print(f"Game '{args.game}' reset to starting position")
        state = load_game_state(args.game)

    # Reconstruct board from saved moves
    try:
        board = reconstruct_board(state["moves"])
    except Exception as e:
        print(f"ERROR: Could not reconstruct game: {e}")
        print("Use --reset to start over")
        return

    print("="*60)
    print(f"GAME: {args.game} (move {len(state['moves'])})")
    print("="*60)
    print(board)
    print(f"FEN: {board.fen()}")
    if state["moves"]:
        print(f"History: {' '.join(state['moves'])}")
    print()

    # Check if already game over
    if board.is_game_over():
        print(f"GAME_OVER: {board.result()}")
        return

    # Apply agent's move if provided
    if args.agent_move:
        turn = "White" if board.turn else "Black"
        legal = [m.uci() for m in board.legal_moves]

        try:
            move = chess.Move.from_uci(args.agent_move)
            if move not in board.legal_moves:
                print(f"ERROR: Illegal move {args.agent_move}")
                print(f"Legal moves: {' '.join(legal[:20])}")
                return
            print(f"AGENT ({turn}): {args.agent_move}")
            board.push(move)
            state["moves"].append(args.agent_move)
        except Exception as e:
            print(f"ERROR: Invalid move {args.agent_move}: {e}")
            return

        if board.is_game_over():
            save_game_state(args.game, state)
            print()
            print(board)
            print(f"GAME_OVER: {board.result()}")
            print(f"Moves: {' '.join(state['moves'])}")
            return

        # Model's turn
        turn = "White" if board.turn else "Black"
        legal = [m.uci() for m in board.legal_moves]
        print(f"MODEL ({turn}) thinking...")
        print(f"Legal: {' '.join(legal[:20])}{'...' if len(legal) > 20 else ''}")

        move, info = get_model_move(generator, board,
                                    0.0 if args.greedy else args.temperature,
                                    args.greedy)

        fallback = info.get('fallback', False)
        print()
        if fallback:
            print(f"MODEL_MOVE: {move.uci()} [FALLBACK]")
        else:
            print(f"MODEL_MOVE: {move.uci()}")
            # Show the reasoning trace for interpretability
            if 'trace' in info:
                print(f"TRACE: {info['trace']}")

        board.push(move)
        state["moves"].append(move.uci())

        # Save updated state
        save_game_state(args.game, state)

        print()
        print(board)
        print(f"FEN: {board.fen()}")
        print(f"Moves: {' '.join(state['moves'])}")

        if board.is_game_over():
            print(f"GAME_OVER: {board.result()}")
        else:
            next_turn = "White" if board.turn else "Black"
            legal = [m.uci() for m in board.legal_moves]
            print(f"NEXT: {next_turn} to move")
            print(f"Legal: {' '.join(legal[:20])}{'...' if len(legal) > 20 else ''}")
    else:
        # No move provided - just show current state
        turn = "White" if board.turn else "Black"
        legal = [m.uci() for m in board.legal_moves]
        print(f"NEXT: {turn} to move")
        print(f"Legal: {' '.join(legal[:20])}{'...' if len(legal) > 20 else ''}")


def play_agent_game(model_path: str, agent_moves_fn,
                    agent_is_white: bool = True, max_moves: int = 200,
                    temperature: float = 0.3, greedy: bool = True):
    """
    Play a game where an external agent provides moves.

    Args:
        model_path: Path to model checkpoint
        agent_moves_fn: Function(board, move_history) -> uci_move_string
        agent_is_white: Whether the agent plays white
        max_moves: Maximum moves before declaring draw
        temperature: Model temperature
        greedy: Use greedy decoding

    Returns:
        dict with game result, moves, and analysis
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, generator = load_model(model_path, device)

    board = chess.Board()
    move_history = []
    model_fallbacks = 0
    model_moves_count = 0
    analysis = []

    while not board.is_game_over() and len(move_history) < max_moves:
        is_agent_turn = (board.turn == chess.WHITE) == agent_is_white

        if is_agent_turn:
            # Agent's turn
            uci_move = agent_moves_fn(board, move_history)
            try:
                move = chess.Move.from_uci(uci_move)
                if move not in board.legal_moves:
                    # Agent made illegal move - loss
                    analysis.append(f"Agent illegal move: {uci_move}")
                    break
            except:
                analysis.append(f"Agent invalid move format: {uci_move}")
                break
            analysis.append(f"Agent: {move.uci()}")
        else:
            # Model's turn
            move, info = get_model_move(generator, board, temperature, greedy)
            model_moves_count += 1
            if info.get('fallback', False):
                model_fallbacks += 1
                analysis.append(f"Model: {move.uci()} [FALLBACK]")
            else:
                analysis.append(f"Model: {move.uci()}")

        board.push(move)
        move_history.append(move)

    result = board.result() if board.is_game_over() else "1/2-1/2"

    return {
        "result": result,
        "moves": [m.uci() for m in move_history],
        "move_count": len(move_history),
        "model_fallback_rate": model_fallbacks / max(model_moves_count, 1),
        "final_fen": board.fen(),
        "analysis": analysis,
        "board_str": str(board)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Play against or evaluate the chess model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Model options
    parser.add_argument("--model", default=None, help="Path to model checkpoint")

    # Play options
    parser.add_argument("--color", default="white", choices=["white", "black"],
                        help="Your color in interactive mode")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding")

    # Auto-play options
    parser.add_argument("--auto", action="store_true", help="Auto-play vs Stockfish")
    parser.add_argument("--games", type=int, default=1, help="Number of games for auto-play")
    parser.add_argument("--sf-depth", type=int, default=5, help="Stockfish depth")
    parser.add_argument("--elo", action="store_true", help="Estimate ELO rating")

    # Eval options
    parser.add_argument("--eval", action="store_true", help="Run evaluation mode")
    parser.add_argument("--positions", type=int, default=50, help="Positions for eval")

    # Agent mode (no stdin - stateful via game files)
    parser.add_argument("--agent", action="store_true", help="Agent mode (no stdin)")
    parser.add_argument("--game", default=None, help="Game name for stateful agent mode")
    parser.add_argument("--agent-move", default=None, help="Agent's next move (UCI)")
    parser.add_argument("--reset", action="store_true", help="Reset game to starting position")

    # Stockfish
    parser.add_argument("--stockfish",
                        default="stockfish")

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Determine model path
    if args.model:
        model_path = args.model
    else:
        model_path = "checkpoints/cnn/cnn_best.pt"

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        if os.path.exists("models"):
            print("Available models:")
            for f in sorted(os.listdir("models")):
                if f.endswith(".pt"):
                    print(f"  models/{f}")
        return 1

    # Load model
    print(f"Loading model from {model_path}...")
    model, generator = load_model(model_path, device)

    # Load Stockfish
    stockfish = None
    if os.path.exists(args.stockfish):
        try:
            stockfish = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        except Exception as e:
            print(f"Warning: Could not load Stockfish: {e}")

    try:
        if args.eval:
            run_eval(args, generator, stockfish)
        elif args.auto:
            play_auto(args, generator, stockfish)
        elif args.agent:
            play_agent_mode(args, generator)
        else:
            play_interactive(args, generator, stockfish)
    finally:
        if stockfish:
            stockfish.quit()

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)

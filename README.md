# Chess Transformer

A transformer-based chess move predictor. CNN encodes board state, transformer generates moves with cross-attention.

**Project Status: Archived** - This was a learning project exploring ML fundamentals through chess. See [Lessons Learned](#lessons-learned) for what worked and what didn't.

## Quick Start

```bash
# Play against the model
python play.py --model checkpoints/cnn/best.pt

# Train from scratch
python train_cnn.py --data data/labeled.pt
```

## Results

| Metric | Value |
|--------|-------|
| Exact match (vs Stockfish) | 29% |
| Legal rate | 100% (constrained decoding) |
| ELO estimate | ~800 |
| Model size | 11M params |

## Architecture

```
Board (8x8x16) --> CNN --> embedding (512-dim)
                              |
         [BOS] --> Transformer --> [rank][file][rank][file][promo][MOVE][EOS]
                   (cross-attn)
```

- **BoardEncoder**: 3-layer CNN, 512-dim output
- **MoveTransformer**: 6-layer decoder with cross-attention to board embedding
- **ConstrainedGenerator**: Masks illegal moves at inference (100% legal)

## What Worked

1. **Constrained decoding** - Masking illegal tokens during generation guarantees legal moves. No more "the model played an impossible move" debugging.

2. **CNN + Transformer hybrid** - Spatial CNN for board understanding, autoregressive transformer for structured move output. Clean separation of concerns.

3. **Token-based move representation** - Representing moves as `[from_rank][from_file][to_rank][to_file][promotion]` tokens with constrained generation. Cleaner than flat 4096-way classification.

4. **Modular training** - Separate `train_cnn.py` from transformer training. CNN can be pretrained/frozen independently.

## What Didn't Work

1. **Supervised learning alone** - 62% accuracy on predicting human moves, but only ~800 Elo play strength. The model learns "what would a human play" not "what wins." RL fine-tuning was planned but never implemented.

2. **No position memory** - CNN only sees current board, not game history. Led to repetition loops (Rh7-Rh8 forever). Workaround: temperature sampling. Real fix: add history to input.

3. **Ambitious scope** - Started with V5 "chain-of-thought" plans (internal MCTS via special tokens) before mastering basics. Should have focused on getting RL working first.

## Lessons Learned

**For ML beginners:**
- Start with a smaller state space. Chess has ~10^44 legal positions. Tic-tac-toe, Connect 4, or checkers would give faster iteration cycles.
- Supervised learning is a great start but insufficient for game-playing. You need RL to optimize for winning, not imitation.
- Don't underestimate data engineering. Most time was spent on PGN parsing, Stockfish labeling, and tensor formatting - not model architecture.

**Technical insights:**
- Constrained decoding > rejection sampling for legality. Let the grammar guide generation.
- Transformer attention patterns are hard to interpret for spatial domains. CNN features + cross-attention is a reasonable hybrid.
- Memory management matters on consumer GPUs. Batch size tuning, gradient accumulation, and profiling are essential.

## Files

| File | Purpose |
|------|---------|
| `chess_transformer.py` | Model: BoardEncoder, MoveTransformer, ConstrainedGenerator |
| `train_cnn.py` | CNN + LinearMoveHead supervised training |
| `play.py` | Interactive play / agent mode |
| `eval.py` | Evaluation vs Stockfish |
| `diagnose.py` | Blunder analysis, ELO diagnostics |
| `datagen/` | PGN parsing, Stockfish labeling, tensor conversion |
| `BACKLOG.md` | Known issues (repetition loops, strength gap) |
| `IDEAS.md` | Research directions (LC0 transfer, RL, CoT) |

## Data Pipeline

```bash
# 1. Download PGN (Lichess elite games)
curl -L -o data/lichess_elite.zip "https://database.nikonoel.fr/lichess_elite_2024-11.zip"
unzip data/lichess_elite.zip -d data/

# 2. Extract positions and human moves
python datagen/pgn_to_jsonl.py --input data/*.pgn --output data/human.jsonl

# 3. Label with Stockfish best moves
python datagen/stockfish_label.py --input data/human.jsonl --output data/stockfish.jsonl

# 4. Convert to PyTorch tensors
python datagen/jsonl_to_pt.py --input data/stockfish.jsonl --output data/stockfish.pt
```

## Future Directions

If continuing this project (or starting fresh):

1. **Smaller game first** - Implement the full pipeline (supervised → RL → play) on Connect 4 or checkers. Much faster iteration.

2. **RL from the start** - Use PPO or similar to train on game outcomes. Supervised pretraining helps but shouldn't be the end goal.

3. **LC0 transfer** - Leela Chess Zero has pretrained chess understanding. Use its embeddings instead of training CNN from scratch.

## Dependencies

```
torch>=2.0
python-chess
tensorboard (optional)
```

Stockfish required for data generation and evaluation. Install to PATH or pass `--stockfish /path/to/stockfish`.

## License

MIT

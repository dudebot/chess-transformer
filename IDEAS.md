# Ideas

Research directions and moonshots. Not on the critical path.

## LC0 Transfer Learning

Use Leela Chess Zero's pretrained trunk (~40M param ResNet) as frozen encoder:

1. Load LC0 weights, chop off policy/value heads
2. Project final embedding to 512-dim (our standard interface)
3. Cross-attend transformer to LC0 embedding
4. Train only transformer - LC0 already "understands chess"

**Why**: Strong position understanding for free. Focus compute on teaching reasoning.

**Dependency**: Modular CNN interface ready (`--freeze-cnn` flag works).

## V5 Chain-of-Thought (Details)

Token format for multi-candidate generation:
```
[BOS] [RESET] e2e4 [MOVE] [SHIFT] [RESET] d2d4 [MOVE] [SHIFT] [COMMIT] [EOS]
```

### Architecture Layers

V5 is NOT just "train transformer differently." It requires three layers:

```
CNN (BoardEncoder)           ← Already works, train with train_cnn.py
        ↓
Transformer (MoveTransformer) ← Generates tokens including RESET/SHIFT/COMMIT
        ↓
Orchestrator (NEW)            ← Interprets tokens, manages search tree
        ↓
Final move
```

**Orchestrator responsibilities:**
- When transformer outputs `[RESET]`: remember current branch, reset state
- When transformer outputs `[SHIFT]`: move to next candidate slot
- When transformer outputs `[COMMIT]`: select best branch, return final move
- Manage state across branches (possibly re-encode board after hypothetical moves?)

**Training challenges:**
- Can't just do next-token prediction
- Need training data with "good" branching traces
- How do you supervise exploration? Self-play? Stockfish-guided?
- This is fundamentally different from CNN supervised training

**play.py implications:**
- Today: `generator.generate_move()` → single move
- V5: `orchestrator.search()` → runs transformer in loop, interprets special tokens

Infrastructure stubs:
- Token definitions: `chess_transformer.py:72-77`
- BranchingGenerator: `chess_transformer.py:547-626` (stub)
- Data generation: `datagen/label_branching.py` (stub)

## Reinforcement Learning (Priority: High)

Supervised learning on human moves gives ~62% accuracy but only ~600-800 Elo play.
The model predicts "what move would a human play" not "what move wins."

**Why RL is needed:**
- Supervised: minimize cross-entropy with human moves
- RL: maximize win probability through self-play or vs engine

**Options:**
1. **Self-play with MCTS** (AlphaZero-style) - expensive but proven
2. **Play vs Stockfish** with reward = game outcome - simpler
3. **Policy gradient** on completed games - lightweight start

**Prerequisite:** Current CNN model is decent initialization - knows legal moves, basic patterns.

## Learned Value Function

Add value head to model for actor-critic RL:
```python
value = model.value_head(board_embedding)  # Predicts win probability
advantage = reward + γ * V(next) - V(current)
```

**Why**: Enables proper credit assignment without Stockfish oracle.

## Regret-Based Rewards

Instead of eval delta, compare to best available move:
```python
reward = eval_after_my_move - eval_after_stockfish_move
```

**Why**: Good moves in bad positions get reward=0, not punishment.

## Data Augmentation (Training Flags)

Add optional augmentation to training, applied randomly in `__getitem__`:

**`--augment-horizontal`** (2x effective data)
- 50% chance to flip board left-right
- Flip move coordinates (file → 7-file)
- Castling/EP flip automatically with tensor
- Teaches: patterns work on both sides of board

**`--augment-vertical`** (2x effective data)
- 50% chance to do color swap + vertical flip
- Swap channels 0-5 ↔ 6-11 (white ↔ black pieces)
- Flip ranks (rank → 7-rank)
- Flip side-to-move channel
- Flip move coordinates vertically
- Teaches: same patterns apply for both colors

Both together = 4x effective data, no storage cost.

Start without augmentation. Add if overfitting.

## Learned Piece Embeddings (Alternative Architecture)

Instead of 16-channel one-hot input, use learned embeddings:
- Input: 64 piece IDs (0-12) instead of 16×8×8 one-hot
- First layer: Embedding(13, d_embed) → learned piece representations
- Smaller transfer to GPU, network learns what matters about each piece

**Decided against (for now)**: Model should focus on learning chess strategy,
not "learning to see." One-hot gives explicit representation for free.
16 channels is negligible cost. Revisit if training shows representation bottleneck.

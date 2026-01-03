# Backlog

Tactical fixes and small improvements. See `IDEAS.md` for research directions.

## Known Issues

### Rh7-Rh8 Loop Bug (Diagnosed 2024-12-29)

CNN model gets stuck in repetitive rook shuffling loops. **Root causes:**

| Factor | Impact |
|--------|--------|
| **No positional memory** | CNN only sees current board - can't remember previous moves |
| **h-file bias in data** | h7h6 is #1 move (0.66%), h2h3 is #2 (0.62%) in training |
| **Greedy decoding** | Same position → same output → deterministic loop |

**Quick fixes:**
1. `--temperature 0.5` breaks loop with randomness
2. Add repetition penalty in `play.py` (track last 4 moves, penalize repeats)

**Real fix:** Add move history to model input, or use RL to learn "don't repeat"

See `diagnose_rh7h8_loop.py` for analysis tools.

### Model Strength Gap

- **Training accuracy:** ~62% move match on elite (2400+ Elo) games
- **Actual play strength:** ~600-800 Elo (below beginner)
- **Why:** Supervised learning teaches "predict human moves" not "win games"
- **Fix:** RL fine-tuning needed

## Diagnostics

- [x] Run `diagnose.py` to understand ELO gap (29% match but 800 ELO) → See above
- [x] Greedy vs sampling comparison → Greedy causes loops, temp=0.5 helps
- [ ] Phase breakdown (opening/middlegame/endgame weakness?)

## Edge Case Encoding

- [ ] Add move counter channel (50-move rule awareness)
- [ ] Add repetition count to encoding (0/1/2 times seen)

## Data

- [ ] Generate SF vs SF games for training (complete games to checkmate)
- [ ] Verify JSONL streaming works for large datasets

## Eval

- [ ] Play 50+ games for better ELO estimate

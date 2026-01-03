# ML Lesson Plan

## Session 1 (Completed Dec 26)

### Solid Understanding
- Cross-entropy loss: `-log(p)` measures surprise, lower p = higher loss
- Softmax: `e^x` makes everything positive, normalizes to probabilities
- Gradient descent: `weight -= lr * gradient` (gradient points uphill, we go down)
- Score weighting: `sigmoid(score * 3)` keeps weights positive (0.05 to 0.95)
- Why CNN for boards: spatial patterns, like images
- Why Transformer for moves: sequential generation, cross-attention to board
- Constrained decoding: mask guarantees legal, model learns structure during training
- Temperature: low = spiky/greedy, high = flat/exploratory
- Token accuracy vs exact match: 87% tokens right but only 32% moves right
- Tail risk: 1 blunder kills you, averages lie

### Fuzzy But Close
- Backprop: chain rule, blame flows backward through layers
- Why RL can do negatives: softmax redistributes (zero-sum), CE is unbounded

---

## Session 2 (TODO)

### RL Fundamentals

**Returns and Gamma (γ = 0.99)**
```
G_t = r_t + γ*r_{t+1} + γ²*r_{t+2} + ...
```
- Why discount: credit assignment. Move 39 matters more than move 5 for a win on move 40
- γ=0.99 means reward 100 steps away is worth 0.99^100 ≈ 37% as much
- γ=1.0 would weight all moves equally (noisy)
- γ=0.0 would only care about immediate reward (myopic)

**Baseline (Variance Reduction)**
```
advantage = return - baseline
```
- Problem: raw returns are noisy (some games just have higher rewards)
- Baseline = running average of returns
- Advantage = "was this better or worse than usual?"
- Reduces variance without changing expected gradient

**Policy Gradient (REINFORCE)**
```
loss = -log_prob * advantage
```
- Positive advantage: increase probability of this action
- Negative advantage: decrease probability of this action
- log_prob: how committed were we to this action?
- The gradient naturally redistributes probability (softmax is zero-sum)

**On-Policy vs Off-Policy**
- On-policy (us): learn from our own moves. Generate game → update → generate new game
- Off-policy: learn from old data or other policies (more sample efficient, more complex)
- We use on-policy because it's simpler and we can generate infinite games

### Code Walkthrough: train_rl.py
- `play_episode()`: generate one game, collect (state, action, reward) tuples
- `compute_returns()`: work backward from terminal reward with gamma
- `train_step_batched()`: recompute forward pass, apply policy gradient
- Baseline update: exponential moving average

---

## Session 3 (TODO)

### Chain-of-Thought / V5 Format

**Why CoT?**
- Current: model outputs one move, no reasoning visible
- Goal: model outputs candidates, we can see what it considered
- Analogy: "show your work" in math class

**Token Format**
```
[BOS] [RESET] e2e4 [MOVE] [SHIFT] [RESET] d2d4 [MOVE] [SHIFT] [COMMIT] [EOS]
```
- RESET: start a new candidate
- SHIFT: end this candidate
- COMMIT: done generating, pick the best

**Training CoT**
- Generate multiple candidates with constrained decoding
- Score each with Stockfish
- Train to prefer generating good candidates first (or use RL to learn selection)

**The Dream**
- Replace MCTS with learned search
- Transformer "thinks out loud" instead of black-box tree search
- Inspectable reasoning: see what the model considered

---

## Quick Reference

| Concept | One-liner |
|---------|-----------|
| Cross-entropy | `-log(p)` - how surprised by correct answer |
| Softmax | `e^x / sum(e^x)` - logits to probabilities |
| Gradient | Points uphill, we subtract to go down |
| Learning rate | Step size, too high = overshoot, too low = slow |
| Backprop | Chain rule - multiply sensitivities backward |
| Score weight | `sigmoid(score*3)` - blunders ~0.05, brilliant ~0.95 |
| Temperature | Divide logits before softmax, low = greedy, high = random |
| Gamma | Discount future rewards, recent moves get more credit |
| Baseline | Average return, makes advantages relative |
| Policy gradient | `-log_prob * advantage` - reshape action distribution |
| On-policy | Learn from own moves, simple but sample-hungry |

---

## Code Chunks to Document (use agents if needed)

If you want to understand specific sections, have an agent add inline comments to:

1. `train_rl.py:111-180` - `play_episode()` game loop
2. `train_rl.py:187-200` - `compute_returns()` discounting
3. `train_rl.py:284-342` - `train_step_batched()` policy gradient
4. `chess_transformer.py:356-448` - `_get_legality_mask()` constrained decoding
5. `chess_transformer.py:450-546` - `generate_move()` token-by-token generation

Ask: "Add inline comments explaining the ML concepts in [file:lines], assume I know Python but not ML"

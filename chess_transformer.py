"""
Chess Transformer - CNN board encoder + Transformer move decoder.

Architecture:
  - BoardEncoder: CNN (16 channels → d_model embedding)
  - MoveTransformer: Decoder with cross-attention to board embedding
  - ConstrainedGenerator: Grammar + legality masking for 100% legal moves

Move format: [BOS] [from_rank] [from_file] [to_rank] [to_file] [promo] [MOVE] [EOS]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import chess
import random
from typing import Optional, List, Tuple, Dict, Any
from enum import IntEnum
from dataclasses import dataclass


# =============================================================================
# Token Types (V2 - Simplified)
# =============================================================================

class Token(IntEnum):
    """
    Token vocabulary for chess move generation.

    V4 format: [BOS] [from_rank] [from_file] [to_rank] [to_file] [promo] [MOVE] [EOS]
    V5 format: [BOS] [RESET] [move...] [SHIFT] [RESET] [move...] [SHIFT] [COMMIT] [EOS]
    """
    PAD = 0
    BOS = 1
    EOS = 2

    # Ranks and files for specifying squares
    RANK_1 = 10
    RANK_2 = 11
    RANK_3 = 12
    RANK_4 = 13
    RANK_5 = 14
    RANK_6 = 15
    RANK_7 = 16
    RANK_8 = 17

    FILE_A = 20
    FILE_B = 21
    FILE_C = 22
    FILE_D = 23
    FILE_E = 24
    FILE_F = 25
    FILE_G = 26
    FILE_H = 27

    # Move construction
    MOVE = 32      # "Coordinates complete, execute this move"

    # Promotion pieces
    PROMO_QUEEN = 40
    PROMO_ROOK = 41
    PROMO_BISHOP = 42
    PROMO_KNIGHT = 43
    NO_PROMO = 44

    # Control flow - RESERVED FOR V5 CHAIN-OF-THOUGHT TRAINING
    # See next_steps.md V5.2 "Linear Branching Format" for usage
    RESET = 50     # V5: Start a new candidate block
    SHIFT = 51     # V5: End this candidate block
    APPLY = 52     # V5: Reserved for interactive mode
    COMMIT = 53    # V5: Stop generation, final answer (also used in V4)

    VOCAB_SIZE = 64  # Reduced from 100 after removing V3 query/response tokens


def token_to_str(token: int) -> str:
    """Convert a token ID to human-readable string."""
    TOKEN_NAMES = {
        Token.PAD: "[PAD]",
        Token.BOS: "[BOS]",
        Token.EOS: "[EOS]",
        Token.RANK_1: "1", Token.RANK_2: "2", Token.RANK_3: "3", Token.RANK_4: "4",
        Token.RANK_5: "5", Token.RANK_6: "6", Token.RANK_7: "7", Token.RANK_8: "8",
        Token.FILE_A: "a", Token.FILE_B: "b", Token.FILE_C: "c", Token.FILE_D: "d",
        Token.FILE_E: "e", Token.FILE_F: "f", Token.FILE_G: "g", Token.FILE_H: "h",
        Token.MOVE: "[MOVE]",
        Token.PROMO_QUEEN: "=Q", Token.PROMO_ROOK: "=R",
        Token.PROMO_BISHOP: "=B", Token.PROMO_KNIGHT: "=N", Token.NO_PROMO: "",
        Token.RESET: "[RESET]", Token.SHIFT: "[SHIFT]",
        Token.APPLY: "[APPLY]", Token.COMMIT: "[COMMIT]",
    }
    return TOKEN_NAMES.get(token, f"[{token}]")


def tokens_to_trace(tokens: List[int]) -> str:
    """Convert token list to human-readable trace string."""
    parts = []
    for t in tokens:
        s = token_to_str(t)
        if s:  # Skip empty strings (like NO_PROMO)
            parts.append(s)
    return " ".join(parts)


def rank_file_to_square(rank_token: int, file_token: int) -> int:
    """Convert rank/file tokens to chess square."""
    rank = rank_token - Token.RANK_1
    file = file_token - Token.FILE_A
    return chess.square(file, rank)


def square_to_tokens(square: int) -> Tuple[int, int]:
    """Convert chess square to rank/file tokens."""
    rank = chess.square_rank(square)
    file = chess.square_file(square)
    return Token.RANK_1 + rank, Token.FILE_A + file


# =============================================================================
# CNN Board Encoder
# =============================================================================

class BoardEncoder(nn.Module):
    """
    Encodes a chess board as a dense vector using CNN.

    Input: (batch, 16, 8, 8) - pieces + metadata planes
    Output: (batch, output_dim) board embedding - standardized to 512 for modularity

    Channels:
      0-5:   White pieces (P, N, B, R, Q, K)
      6-11:  Black pieces (p, n, b, r, q, k)
      12:    Side to move (all 1s = white, all 0s = black)
      13:    Castling rights (corners: h1=K, a1=Q, h8=k, a8=q)
      14:    En passant file highlighted
      15:    Reserved (zeros)

    Note: output_dim is standardized to allow mixing different CNN and transformer
    sizes. See research_v4_cleanup_tasks/cnn-transformer-modularization.md
    """

    # Standard output dimension for modular interface
    STANDARD_OUTPUT_DIM = 512

    def __init__(self, d_model: int = 256, channels: List[int] = None, output_dim: int = None):
        super().__init__()

        if channels is None:
            channels = [64, 128, 256, 256]  # default

        # If output_dim not specified, use standard 512 for new models
        # For backward compat, legacy models used d_model directly
        if output_dim is None:
            output_dim = self.STANDARD_OUTPUT_DIM

        self.output_dim = output_dim

        # Build CNN layers dynamically
        layers = []
        in_ch = 16  # 16 input channels
        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)

        # Flatten spatial dimensions to preserve position info
        self.fc = nn.Linear(channels[-1] * 64, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 16, 8, 8) board tensor
        Returns:
            (batch, d_model) board embedding
        """
        x = self.conv(x)
        x = x.flatten(1)  # (batch, channels[-1] * 64)
        x = self.fc(x)
        x = self.norm(x)
        return x

    @staticmethod
    def board_to_tensor(board: chess.Board, device: torch.device) -> torch.Tensor:
        """
        Convert chess.Board to tensor representation (16 channels).

        Matches train_v3.py board_to_tensor_v3() exactly.
        """
        tensor = torch.zeros(16, 8, 8, device=device)

        # Channels 0-11: Piece positions
        for square in range(64):
            piece = board.piece_at(square)
            if piece is not None:
                rank = chess.square_rank(square)
                file = chess.square_file(square)
                # Channel: piece_type-1 + (0 if white else 6)
                channel = (piece.piece_type - 1) + (0 if piece.color else 6)
                tensor[channel, rank, file] = 1.0

        # Channel 12: Side to move
        tensor[12, :, :] = 1.0 if board.turn else 0.0

        # Channel 13: Castling rights (encoded in corner squares)
        # White kingside (K) -> h1 corner
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[13, 0, 7] = 1.0
        # White queenside (Q) -> a1 corner
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[13, 0, 0] = 1.0
        # Black kingside (k) -> h8 corner
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[13, 7, 7] = 1.0
        # Black queenside (q) -> a8 corner
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[13, 7, 0] = 1.0

        # Channel 14: En passant target file (entire file highlighted)
        if board.ep_square is not None:
            ep_file = chess.square_file(board.ep_square)
            tensor[14, :, ep_file] = 1.0

        # Channel 15: Reserved (all zeros)

        return tensor


# =============================================================================
# Transformer (Moves Only)
# =============================================================================

class MoveTransformer(nn.Module):
    """
    Transformer decoder that generates move tokens with cross-attention to board.

    Uses TransformerDecoder so the model can attend to board embedding at each step.

    Note: board_dim is the dimension of the board encoder output (standardized to 512).
    The transformer projects this to its internal d_model via board_proj.
    See research_v4_cleanup_tasks/cnn-transformer-modularization.md
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 6,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 256,
        board_dim: int = 512  # Standard CNN output dimension
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_seq_len
        self.board_dim = board_dim

        # Token embeddings
        self.token_emb = nn.Embedding(Token.VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        # Board projection for cross-attention memory (512 -> d_model)
        self.board_proj = nn.Linear(board_dim, d_model)

        # Transformer decoder with cross-attention
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Output head
        self.output = nn.Linear(d_model, Token.VOCAB_SIZE)

    def forward(
        self,
        tokens: torch.Tensor,
        board_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            tokens: (batch, seq_len) token ids
            board_emb: (batch, d_model) board embedding from CNN

        Returns:
            (batch, seq_len, vocab_size) logits
        """
        B, T = tokens.shape
        positions = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, -1)

        x = self.token_emb(tokens) + self.pos_emb(positions)

        # Board as memory for cross-attention
        memory = self.board_proj(board_emb).unsqueeze(1)

        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=tokens.device), diagonal=1).bool()

        x = self.decoder(x, memory, tgt_mask=mask)
        return self.output(x)


# =============================================================================
# Constrained Generator (V4 - grammar + legality masking)
# =============================================================================

class ConstrainedGenerator:
    """
    Generates moves with grammar and legality masking.

    V4 move format: [BOS] [from_rank] [from_file] [to_rank] [to_file] [promo] [MOVE] [EOS]

    At each position, we mask the vocabulary to only allow valid tokens:
    - Grammar masking: Position 1,3 = ranks only, Position 2,4 = files only, etc.
    - Legality masking: Only allow squares/moves that are actually legal.

    This guarantees 100% legal output with zero fallbacks.
    """

    def __init__(
        self,
        board_encoder: BoardEncoder,
        move_transformer: MoveTransformer,
        device: torch.device
    ):
        self.board_encoder = board_encoder
        self.move_transformer = move_transformer
        self.device = device

        # Precompute grammar masks (position-based, board-independent)
        # These live on GPU permanently - zero CPU→GPU overhead at inference
        self._init_grammar_masks()

    def _init_grammar_masks(self):
        """Precompute grammar masks for each token position."""
        # Move format: [BOS] [from_rank] [from_file] [to_rank] [to_file] [promo] [MOVE] [EOS]
        # Positions:     0        1           2          3         4        5       6      7

        self.grammar_masks = []

        for pos in range(8):
            mask = torch.zeros(Token.VOCAB_SIZE, dtype=torch.bool, device=self.device)

            if pos == 0:
                mask[Token.BOS] = True
            elif pos in [1, 3]:  # from_rank or to_rank
                for r in range(Token.RANK_1, Token.RANK_8 + 1):
                    mask[r] = True
            elif pos in [2, 4]:  # from_file or to_file
                for f in range(Token.FILE_A, Token.FILE_H + 1):
                    mask[f] = True
            elif pos == 5:  # promotion
                for p in range(Token.PROMO_QUEEN, Token.NO_PROMO + 1):
                    mask[p] = True
            elif pos == 6:  # MOVE
                mask[Token.MOVE] = True
            elif pos == 7:  # EOS
                mask[Token.EOS] = True

            self.grammar_masks.append(mask)

    def _get_legality_mask(
        self,
        board: chess.Board,
        position: int,
        from_rank: Optional[int] = None,
        from_file: Optional[int] = None,
        to_rank: Optional[int] = None
    ) -> torch.Tensor:
        """
        Build legality mask based on board state and tokens generated so far.

        WHAT IS LEGALITY MASKING?
        -------------------------
        The model generates moves one token at a time: [SOS, from_rank, from_file,
        to_rank, to_file, promo, MOVE, EOS]. Without masking, the model might predict
        illegal tokens (e.g., moving from an empty square). Legality masking sets
        impossible tokens to probability=0 BEFORE sampling, guaranteeing legal output.

        HOW IT WORKS:
        - Returns a boolean mask where True = "this token is allowed"
        - The mask is applied to model logits: illegal tokens get -infinity
        - Each position needs different logic because constraints are cumulative:
          position 1 (from_rank): which ranks have pieces that can move?
          position 2 (from_file): given from_rank, which files have movable pieces?
          position 3 (to_rank): given from-square, which destination ranks are legal?
          position 4 (to_file): given from-square + to_rank, which files are legal?
          position 5 (promo): is this a pawn promotion? if so, allow Q/R/B/N choices

        NOTE: This runs on CPU (requires python-chess) then transfers to GPU.
        The mask is small (~64 floats), transfer is ~0.01ms vs ~1-10ms forward pass.
        If you're debugging performance issues, this is a place to check.
        """
        # Start with all tokens disallowed; we'll enable only valid ones
        mask = torch.zeros(Token.VOCAB_SIZE, dtype=torch.bool)
        legal_moves = list(board.legal_moves)

        # POSITION 1: from_rank
        # We haven't generated any tokens yet, so scan ALL legal moves to find
        # which ranks contain pieces that can move. E.g., if pawns on rank 2 and
        # knight on rank 1 can move, allow tokens for ranks 1 and 2.
        if position == 1:
            valid_ranks = set()
            for move in legal_moves:
                rank = chess.square_rank(move.from_square)
                valid_ranks.add(Token.RANK_1 + rank)
            for r in valid_ranks:
                mask[r] = True

        # POSITION 2: from_file
        # We already generated from_rank, so filter legal moves to only those
        # starting from that rank. Then find which files on that rank have pieces.
        # E.g., if from_rank=2 and pawns on a2,c2,e2 can move, allow files a,c,e.
        elif position == 2:
            if from_rank is not None:
                rank_idx = from_rank - Token.RANK_1
                valid_files = set()
                for move in legal_moves:
                    if chess.square_rank(move.from_square) == rank_idx:
                        file = chess.square_file(move.from_square)
                        valid_files.add(Token.FILE_A + file)
                for f in valid_files:
                    mask[f] = True

        # POSITION 3: to_rank
        # We know the exact from-square now (from_rank + from_file). Filter legal
        # moves to only those FROM this square, then find valid destination ranks.
        # E.g., knight on e4 can jump to ranks 2,3,5,6 - allow those rank tokens.
        elif position == 3:
            if from_rank is not None and from_file is not None:
                from_sq = rank_file_to_square(from_rank, from_file)
                valid_ranks = set()
                for move in legal_moves:
                    if move.from_square == from_sq:
                        rank = chess.square_rank(move.to_square)
                        valid_ranks.add(Token.RANK_1 + rank)
                for r in valid_ranks:
                    mask[r] = True

        # POSITION 4: to_file
        # We have from-square and to_rank. Filter to moves matching both, then
        # find which files on the destination rank are valid targets.
        # E.g., knight from e4 going to rank 6 can land on d6 or f6 - allow d,f.
        elif position == 4:
            if from_rank is not None and from_file is not None and to_rank is not None:
                from_sq = rank_file_to_square(from_rank, from_file)
                to_rank_idx = to_rank - Token.RANK_1
                valid_files = set()
                for move in legal_moves:
                    if move.from_square == from_sq and chess.square_rank(move.to_square) == to_rank_idx:
                        file = chess.square_file(move.to_square)
                        valid_files.add(Token.FILE_A + file)
                for f in valid_files:
                    mask[f] = True

        # POSITION 5: promotion token
        # Check if this move is a pawn reaching the back rank (promotion).
        # If yes: allow Q/R/B/N tokens so model can choose promotion piece.
        # If no: only allow NO_PROMO token (most moves aren't promotions).
        elif position == 5:
            if from_rank is not None and from_file is not None and to_rank is not None:
                from_sq = rank_file_to_square(from_rank, from_file)
                to_rank_idx = to_rank - Token.RANK_1
                # Check if any matching legal move has a promotion
                is_promotion = False
                for move in legal_moves:
                    if (move.from_square == from_sq and
                        chess.square_rank(move.to_square) == to_rank_idx and
                        move.promotion is not None):
                        is_promotion = True
                        break

                if is_promotion:
                    # All 4 promotion choices are legal; model picks strategically
                    mask[Token.PROMO_QUEEN] = True
                    mask[Token.PROMO_ROOK] = True
                    mask[Token.PROMO_BISHOP] = True
                    mask[Token.PROMO_KNIGHT] = True
                else:
                    # Not a promotion - only NO_PROMO is valid
                    mask[Token.NO_PROMO] = True
        else:
            # Positions 0 (SOS), 6 (MOVE), 7 (EOS) are fixed tokens with no
            # board-dependent constraints. Use the pre-built grammar mask.
            return self.grammar_masks[position]

        # Safety fallback: if mask is empty (shouldn't happen with correct logic),
        # use grammar mask to prevent crash. Indicates a bug if triggered.
        if not mask.any():
            return self.grammar_masks[position]

        # Transfer boolean mask to GPU for use in forward pass.
        # Tensor is tiny (~64 bools), so CPU->GPU transfer overhead is negligible.
        return mask.to(self.device)

    @torch.no_grad()  # PYTORCH: Don't build computation graph (saves memory during inference)
    def generate_move(
        self,
        board: chess.Board,
        temperature: float = 1.0,
        greedy: bool = False
    ) -> Tuple[chess.Move, Dict[str, Any]]:
        """
        Generate a legal move using constrained decoding.

        With full legality masking, this always succeeds - no retries needed.

        CONSTRAINED DECODING OVERVIEW:
        Instead of letting the model output ANY token and hoping it's valid,
        we mask out illegal tokens BEFORE sampling. This guarantees the output
        is always a legal chess move - the model can only "see" valid options.

        TOKEN-BY-TOKEN GENERATION:
        Like autocomplete, we generate one token at a time. Each token depends
        on all previous tokens. For a chess move, we generate 8 tokens:
        BOS -> from_rank -> from_file -> to_rank -> to_file -> promo -> MOVE -> EOS
        """
        # Encode board state into a vector representation the transformer can use
        # PYTORCH: .unsqueeze(0) adds a batch dimension. Models expect [batch, ...] shape
        # even for single examples. Shape goes from [8,8,17] to [1,8,8,17].
        board_tensor = BoardEncoder.board_to_tensor(board, self.device).unsqueeze(0)
        board_emb = self.board_encoder(board_tensor)

        # Begin-of-sequence token signals "start generating a move"
        tokens = [Token.BOS]

        # We track partial move info to compute legality masks for later tokens
        # e.g., once we know from_square, we can mask to only legal destinations
        from_rank = None
        from_file = None
        to_rank = None
        to_file = None
        promotion = None

        # LOG PROBABILITY TRACKING (for Reinforcement Learning):
        # We sum log(P(token)) for each chosen token. This gives log(P(full_move)).
        # During RL training, we multiply this by a reward signal to update weights.
        # Higher log_prob = model was confident; lower = model was uncertain.
        total_log_prob = 0.0

        # AUTOREGRESSIVE LOOP: Generate 7 tokens after BOS
        # Each iteration: run model -> mask invalid tokens -> sample one -> append
        for position in range(1, 8):
            # Run the transformer: given tokens so far + board, predict next token
            # logits = raw scores for each possible token (higher = more likely)
            # PYTORCH: torch.tensor() creates a tensor from Python list. device= puts it on GPU.
            token_tensor = torch.tensor([tokens], device=self.device)
            logits = self.move_transformer(token_tensor, board_emb)
            # PYTORCH: [0, -1, :] indexes into [batch=0, last_position, all_vocab_scores]
            next_logits = logits[0, -1, :]

            # GRAMMAR MASK: Which tokens are syntactically valid at this position?
            # e.g., position 1 must be a rank token (1-8), not a file or promotion
            grammar_mask = self.grammar_masks[position]

            # LEGALITY MASK: Which tokens lead to legal chess moves?
            # Position 1-2: which squares have our pieces?
            # Position 3-4: which squares can that piece legally move to?
            # Position 5: is promotion required/allowed?
            if position <= 5:  # Positions that need legality masking
                legality_mask = self._get_legality_mask(
                    board, position, from_rank, from_file, to_rank
                )
                # COMBINE MASKS: Token must pass BOTH grammar AND legality checks
                # This is the key constraint - we can only sample valid options
                combined_mask = grammar_mask & legality_mask
            else:
                # Positions 6-7 (MOVE, EOS) are deterministic - just grammar
                combined_mask = grammar_mask

            # Set masked token scores to -infinity so they get 0 probability
            next_logits = next_logits.masked_fill(~combined_mask, float('-inf'))

            # Convert logits to log probabilities (for RL tracking)
            # Divide by temperature before softmax to control randomness
            log_probs = F.log_softmax(next_logits / max(temperature, 1e-8), dim=-1)

            # SAMPLING: Pick the next token
            if greedy:
                # Greedy: always pick the highest-scoring token (deterministic)
                next_token = next_logits.argmax().item()
            else:
                # TEMPERATURE EFFECT on sampling:
                # temp=1.0: Sample proportional to model's probabilities
                # temp<1.0: Sharpen distribution - favor high-prob tokens more
                # temp>1.0: Flatten distribution - more random/exploratory
                # temp->0: Becomes greedy; temp->inf: Becomes uniform random
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1).item()  # Random sample

            # Add log P(this token) to running total for RL training
            # PYTORCH: .item() extracts a Python float from a 0-dimensional tensor
            total_log_prob += log_probs[next_token].item()

            tokens.append(next_token)

            # Store decoded token values for next iteration's legality mask
            if position == 1:
                from_rank = next_token
            elif position == 2:
                from_file = next_token
            elif position == 3:
                to_rank = next_token
            elif position == 4:
                to_file = next_token
            elif position == 5:
                # Convert promotion token to chess.py piece type
                if next_token != Token.NO_PROMO:
                    promo_map = {
                        Token.PROMO_QUEEN: chess.QUEEN,
                        Token.PROMO_ROOK: chess.ROOK,
                        Token.PROMO_BISHOP: chess.BISHOP,
                        Token.PROMO_KNIGHT: chess.KNIGHT
                    }
                    promotion = promo_map.get(next_token)

        # Convert token sequence back to a chess.Move object
        from_square = rank_file_to_square(from_rank, from_file)
        to_square = rank_file_to_square(to_rank, to_file)
        move = chess.Move(from_square, to_square, promotion=promotion)

        return move, {
            'tokens': len(tokens),
            'trace': tokens_to_trace(tokens),
            'raw_tokens': tokens.copy(),
            'fallback': False,
            'log_prob': total_log_prob  # For RL: sum of log P(each token)
        }


# Backwards compatibility alias
GroundedGenerator = ConstrainedGenerator


# =============================================================================
# V5 Branching Generator (STUB - NOT YET IMPLEMENTED)
# =============================================================================

class BranchingGenerator:
    """
    V5 Chain-of-Thought generator that produces multiple candidate moves.

    Token format:
        [BOS] [RESET] move1 [MOVE] [SHIFT] [RESET] move2 [MOVE] [SHIFT] [COMMIT] [EOS]

    The generator produces multiple candidates, then selects the best one
    based on confidence or learned selection.

    TODO:
        - [ ] Implement candidate generation loop
        - [ ] Parse RESET/SHIFT blocks
        - [ ] Implement selection strategy (confidence, learned, etc.)
        - [ ] Handle variable number of candidates
        - [ ] Integrate with ConstrainedGenerator for legal move masking

    See:
        - next_steps.md → Priority 6
        - datagen/label_branching.py → Training data generation
        - research_v4_cleanup_tasks/self-play-rl-design.md → Selection via RL
    """

    def __init__(
        self,
        board_encoder: BoardEncoder,
        move_transformer: MoveTransformer,
        device: torch.device,
        max_candidates: int = 3
    ):
        self.board_encoder = board_encoder
        self.move_transformer = move_transformer
        self.device = device
        self.max_candidates = max_candidates
        raise NotImplementedError(
            "BranchingGenerator is not yet implemented. "
            "See chess_transformer.py TODOs and next_steps.md Priority 6."
        )

    def generate_candidates(
        self,
        board: 'chess.Board',
        temperature: float = 0.7
    ) -> List[Tuple['chess.Move', float]]:
        """
        Generate multiple candidate moves with confidence scores.

        Returns:
            List of (move, confidence) tuples.
        """
        raise NotImplementedError("TODO: Implement candidate generation")

    def select_best(
        self,
        candidates: List[Tuple['chess.Move', float]],
        strategy: str = "confidence"
    ) -> 'chess.Move':
        """
        Select best move from candidates.

        Strategies:
            - "confidence": Pick highest confidence
            - "first": Pick first generated (for ablation)
            - "random": Random selection (for ablation)
            - "value": Use learned value function (requires RL training)
        """
        raise NotImplementedError("TODO: Implement selection strategies")

    def generate_move(
        self,
        board: 'chess.Board',
        temperature: float = 0.7
    ) -> Tuple['chess.Move', dict]:
        """
        Generate a move using chain-of-thought reasoning.

        Returns:
            (best_move, info_dict) where info contains candidates and selection info.
        """
        raise NotImplementedError("TODO: Implement full generation pipeline")


# =============================================================================
# Simple Linear Head for CNN-only Inference
# =============================================================================

class LinearMoveHead(nn.Module):
    """
    Simple linear head for CNN-only move prediction (no transformer).

    Takes the 512-dim board embedding and directly predicts move probabilities.
    This is useful for:
    - Ablation studies (how much does transformer help?)
    - Fast inference when you don't need multi-step reasoning
    - Warm-starting before adding transformer

    Outputs 4096 logits for all (from_sq, to_sq) pairs.
    Index = from_sq * 64 + to_sq
    Promotion always to queen (underpromotion is <1% of moves).
    """

    def __init__(self, board_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(board_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.move_head = nn.Linear(hidden_dim, 4096)  # 64 * 64 = all from-to pairs

    def forward(self, board_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            board_emb: (batch, 512) board embedding from CNN

        Returns:
            (batch, 4096) move logits where index = from_sq * 64 + to_sq
        """
        x = F.relu(self.fc1(board_emb))
        x = F.relu(self.fc2(x))
        return self.move_head(x)

    def predict_move(self, board: 'chess.Board', board_encoder: BoardEncoder, device: torch.device) -> 'chess.Move':
        """Convenience method: board -> move prediction with legality masking."""
        board_tensor = BoardEncoder.board_to_tensor(board, device).unsqueeze(0)
        board_emb = board_encoder(board_tensor)
        logits = self(board_emb)[0]  # (4096,)

        # Build legal move mask
        legal_moves = list(board.legal_moves)
        legal_mask = torch.zeros(4096, dtype=torch.bool, device=device)
        for m in legal_moves:
            idx = m.from_square * 64 + m.to_square
            legal_mask[idx] = True

        # Mask and get best move
        logits[~legal_mask] = float('-inf')
        move_idx = logits.argmax().item()

        from_sq = move_idx // 64
        to_sq = move_idx % 64

        # Handle promotion (always queen)
        move = chess.Move(from_sq, to_sq)
        if move not in board.legal_moves:
            # Must be a promotion - add queen
            move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)

        return move


# =============================================================================
# Full Model
# =============================================================================

class ChessModel(nn.Module):
    """Complete model: CNN encoder + Move transformer decoder."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 6,
        d_ff: int = 1024,
        cnn_channels: List[int] = None,
        dropout: float = 0.1,
        board_dim: int = 512  # Standard CNN output dimension
    ):
        super().__init__()
        self.board_dim = board_dim
        self.board_encoder = BoardEncoder(d_model, channels=cnn_channels, output_dim=board_dim)
        self.move_transformer = MoveTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout,
            board_dim=board_dim
        )

    def forward(
        self,
        board_tensor: torch.Tensor,
        tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            board_tensor: (batch, 16, 8, 8)
            tokens: (batch, seq_len)
        Returns:
            (batch, seq_len, vocab_size) logits
        """
        board_emb = self.board_encoder(board_tensor)
        logits = self.move_transformer(tokens, board_emb)
        return logits


# =============================================================================
# Model Factory
# =============================================================================

MODEL_CONFIGS = {
    "small": {
        "cnn_channels": [64, 128, 256],
        "d_model": 256,
        "n_heads": 4,
        "n_layers": 6,
        "d_ff": 1024,
    },
    "medium": {
        "cnn_channels": [128, 256, 512],
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 8,
        "d_ff": 2048,
    },
    "large": {
        "cnn_channels": [128, 256, 512],
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "d_ff": 3072,
    },
    "xlarge": {
        "cnn_channels": [256, 512, 1024],
        "d_model": 1024,
        "n_heads": 16,
        "n_layers": 16,
        "d_ff": 4096,
    },
}


def create_model(size: str = "small", board_dim: int = 512) -> ChessModel:
    """Create a chess model with preset size configuration.

    Args:
        size: Model size preset ("small", "medium", "large", "xlarge")
        board_dim: CNN output dimension (standardized to 512 for modularity)
    """
    cfg = MODEL_CONFIGS.get(size, MODEL_CONFIGS["small"])
    return ChessModel(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        cnn_channels=cfg["cnn_channels"],
        board_dim=board_dim,
    )


# =============================================================================
# Training Data Generation
# =============================================================================

def encode_move_simple(board: chess.Board, move: chess.Move) -> List[int]:
    """
    Encode a move as a simple token sequence (no tool calls).

    Stage 1 training: just learn to output valid move syntax.
    """
    tokens = [Token.BOS]

    # From square
    from_rank, from_file = square_to_tokens(move.from_square)
    tokens.extend([from_rank, from_file])

    # To square
    to_rank, to_file = square_to_tokens(move.to_square)
    tokens.extend([to_rank, to_file])

    # Promotion
    if move.promotion:
        promo_map = {
            chess.QUEEN: Token.PROMO_QUEEN,
            chess.ROOK: Token.PROMO_ROOK,
            chess.BISHOP: Token.PROMO_BISHOP,
            chess.KNIGHT: Token.PROMO_KNIGHT
        }
        tokens.append(promo_map[move.promotion])
    else:
        tokens.append(Token.NO_PROMO)

    tokens.append(Token.MOVE)
    tokens.append(Token.COMMIT)
    tokens.append(Token.EOS)

    return tokens


# =============================================================================
# Dataset
# =============================================================================

class MoveDataset(torch.utils.data.Dataset):
    """Dataset of (board, move) pairs for V4 training."""

    def __init__(
        self,
        positions: List[str],  # FEN strings
        moves: List[str],      # UCI moves
        max_len: int = 16      # V4 moves are short: [BOS] r f r f promo [MOVE] [EOS] = 8 tokens
    ):
        self.positions = positions
        self.moves = moves
        self.max_len = max_len

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        board = chess.Board(self.positions[idx])
        move = chess.Move.from_uci(self.moves[idx])

        # Encode board
        board_tensor = BoardEncoder.board_to_tensor(board, torch.device('cpu'))

        # Encode move sequence (V4: simple encoding only)
        tokens = encode_move_simple(board, move)

        # Pad
        tokens = tokens[:self.max_len]
        tokens = tokens + [Token.PAD] * (self.max_len - len(tokens))

        return {
            'board': board_tensor,
            'input_ids': torch.tensor(tokens[:-1], dtype=torch.long),
            'target_ids': torch.tensor(tokens[1:], dtype=torch.long)
        }



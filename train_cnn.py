#!/usr/bin/env python3
"""
Phase 1 Training: CNN (BoardEncoder) + LinearMoveHead for chess move prediction.

This trains the CNN to predict moves directly without the transformer.
Useful for:
- Pre-training CNN before adding transformer
- Ablation studies (how much does transformer add?)
- Fast inference baseline

Architecture:
    BoardEncoder (16ch -> d_model -> 512) -> LinearMoveHead (512 -> from/to/promo)

Loss:
    CrossEntropy on move prediction (4096 = 64 from * 64 to squares)

Usage:
    # Preprocess first (recommended - eliminates CPU bottleneck):
    python datagen/preprocess_data.py --input data/positions.jsonl --output data/positions.pt
    python train_cnn.py --data data/positions.pt --epochs 10 --batch-size 256

    # Or use JSONL directly (slower, uses workers):
    python train_cnn.py --data data/positions.jsonl --epochs 10 --batch-size 256 --num-workers 4

    # With all options
    python train_cnn.py \\
        --data data/positions.pt \\
        --batch-size 256 \\
        --lr 1e-3 \\
        --epochs 20 \\
        --save-dir checkpoints/cnn \\
        --log-dir runs/cnn \\
        --model-size small \\
        --seed 42
"""

import argparse
import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

import chess
from chess_transformer import BoardEncoder, LinearMoveHead, MODEL_CONFIGS


# =============================================================================
# Move Encoding Utilities
# =============================================================================

def uci_to_labels(uci_move: str) -> Tuple[int, int, int]:
    """
    Convert UCI move string to (from_square, to_square, promotion) labels.

    Square encoding: file * 8 + rank
        e2 = file 4, rank 1 -> 4*8 + 1 = 33
        e4 = file 4, rank 3 -> 4*8 + 3 = 35

    Promotion encoding: 0=none, 1=queen, 2=rook, 3=bishop, 4=knight

    Args:
        uci_move: Move in UCI format, e.g., "e2e4", "e7e8q"

    Returns:
        (from_square, to_square, promotion) as integer labels
    """
    # Parse from/to squares
    from_file = ord(uci_move[0]) - ord('a')  # 0-7
    from_rank = int(uci_move[1]) - 1          # 0-7
    to_file = ord(uci_move[2]) - ord('a')     # 0-7
    to_rank = int(uci_move[3]) - 1            # 0-7

    # Square = file * 8 + rank (to match chess.square convention)
    from_sq = from_file * 8 + from_rank
    to_sq = to_file * 8 + to_rank

    # Promotion piece
    if len(uci_move) > 4:
        promo_char = uci_move[4].lower()
        promo_map = {'q': 1, 'r': 2, 'b': 3, 'n': 4}
        promotion = promo_map.get(promo_char, 0)
    else:
        promotion = 0  # No promotion

    return from_sq, to_sq, promotion


def labels_to_uci(from_sq: int, to_sq: int, promotion: int) -> str:
    """Convert labels back to UCI string (for debugging/eval)."""
    from_file = from_sq // 8
    from_rank = from_sq % 8
    to_file = to_sq // 8
    to_rank = to_sq % 8

    uci = f"{chr(ord('a') + from_file)}{from_rank + 1}{chr(ord('a') + to_file)}{to_rank + 1}"

    if promotion > 0:
        promo_chars = ['', 'q', 'r', 'b', 'n']
        uci += promo_chars[promotion]

    return uci


# =============================================================================
# Dataset
# =============================================================================

@dataclass
class TrainingExample:
    """A single training example."""
    fen: str
    best_move: str
    ply: int
    score: float


# Cache CPU device to avoid creating millions of device objects
_CPU_DEVICE = torch.device('cpu')


def load_labeled_data(path: str, limit: Optional[int] = None) -> List[TrainingExample]:
    """Load labeled positions from JSONL file."""
    examples = []

    print(f"Loading data from {path}...")
    start = time.time()

    with open(path, 'r') as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            item = json.loads(line)
            examples.append(TrainingExample(
                fen=item['fen'],
                best_move=item['best_move'],
                ply=item.get('ply', 30),
                score=item.get('score', 0.0)
            ))

    elapsed = time.time() - start
    print(f"Loaded {len(examples):,} examples in {elapsed:.1f}s")

    return examples


class CNNDataset(Dataset):
    """Dataset for CNN-only training with from/to/promo labels."""

    def __init__(self, examples: List[TrainingExample]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        board = chess.Board(ex.fen)

        # Encode board (16, 8, 8) - use cached CPU device to avoid object creation overhead
        board_tensor = BoardEncoder.board_to_tensor(board, _CPU_DEVICE)

        # Encode move as (from_sq, to_sq, promotion) labels
        from_sq, to_sq, promotion = uci_to_labels(ex.best_move)

        return {
            'board': board_tensor,
            'from_sq': torch.tensor(from_sq, dtype=torch.long),
            'to_sq': torch.tensor(to_sq, dtype=torch.long),
            'promotion': torch.tensor(promotion, dtype=torch.long),
        }


class PreprocessedDataset(Dataset):
    """
    Dataset for precomputed .pt files (v2 compact format).

    Returns raw packed tensors - expansion happens on GPU in training loop.
    """

    def __init__(self, path: str):
        print(f"Loading preprocessed data from {path}...")
        start = time.time()

        data = torch.load(path, weights_only=True)

        self.format_version = data.get('format_version', 1)
        self.boards = data['boards']      # (N, 34) uint8
        self.from_sq = data['from_sq']    # (N,)
        self.to_sq = data['to_sq']        # (N,)
        self.promo = data['promo']        # (N,)

        elapsed = time.time() - start
        print(f"Loaded {len(self):,} examples in {elapsed:.1f}s (format v{self.format_version})")

    def __len__(self):
        return len(self.from_sq)

    def __getitem__(self, idx):
        return {
            'board': self.boards[idx],
            'from_sq': self.from_sq[idx].long(),
            'to_sq': self.to_sq[idx].long(),
            'promotion': self.promo[idx].long(),
        }


# =============================================================================
# Reproducibility
# =============================================================================

def set_seed(seed: int):
    """Set all seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logging(run_name: str) -> logging.Logger:
    """Setup logging to both file and console."""
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/{run_name}.log"

    logger = logging.getLogger(run_name)
    logger.setLevel(logging.INFO)
    logger.handlers = []

    # File handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(ch)

    return logger


# =============================================================================
# GPU Batch Expansion
# =============================================================================

def expand_batch_gpu(packed: torch.Tensor) -> torch.Tensor:
    """
    Expand (batch, 34) uint8 packed tensors to (batch, 16, 8, 8) float32 on GPU.

    Fully vectorized - no Python loops. Much faster than CPU expansion in workers.
    """
    B = packed.shape[0]
    device = packed.device
    tensor = torch.zeros(B, 16, 8, 8, device=device, dtype=torch.float32)

    # Unpack nibbles for all samples at once
    board_bytes = packed[:, :32].to(torch.int32)  # (B, 32)
    low_nibbles = board_bytes & 0xF                # (B, 32)
    high_nibbles = (board_bytes >> 4) & 0xF        # (B, 32)

    # Interleave to get (B, 64) nibbles
    nibbles = torch.zeros(B, 64, dtype=torch.int32, device=device)
    nibbles[:, 0::2] = low_nibbles
    nibbles[:, 1::2] = high_nibbles

    # Extract piece type (bits 0-2) and color (bit 3)
    piece_types = nibbles & 0x7       # (B, 64)
    colors = (nibbles >> 3) & 0x1     # (B, 64)

    # Channel = (piece_type - 1) + 6 * color
    channels = (piece_types - 1) + 6 * colors  # (B, 64)

    # Square coordinates (python-chess convention: sq = file + rank * 8)
    sq_indices = torch.arange(64, device=device)
    ranks = sq_indices // 8  # (64,)
    files = sq_indices % 8   # (64,)

    # Scatter pieces: for occupied squares, set tensor[batch, channel, rank, file] = 1
    occupied = piece_types > 0  # (B, 64)
    b_idx, sq_idx = occupied.nonzero(as_tuple=True)
    tensor[b_idx, channels[b_idx, sq_idx], ranks[sq_idx], files[sq_idx]] = 1.0

    # Metadata byte (index 32)
    meta = packed[:, 32].to(torch.int32)  # (B,)

    # Channel 12: side to move (1 = white, 0 = black)
    side = (1 - (meta & 1)).float()  # (B,)
    tensor[:, 12, :, :] = side.view(B, 1, 1)

    # Channel 13: castling rights
    tensor[:, 13, 0, 7] = ((meta >> 1) & 1).float()  # white kingside
    tensor[:, 13, 0, 0] = ((meta >> 2) & 1).float()  # white queenside
    tensor[:, 13, 7, 7] = ((meta >> 3) & 1).float()  # black kingside
    tensor[:, 13, 7, 0] = ((meta >> 4) & 1).float()  # black queenside

    # Channel 14: en passant file
    ep_file = (meta >> 5) & 0x7  # (B,)
    has_ep = ep_file != 7  # (B,) bool

    # Vectorized EP: create indices for samples with EP and scatter
    if has_ep.any():
        ep_batch_idx = has_ep.nonzero(as_tuple=True)[0]
        ep_files = ep_file[ep_batch_idx]
        # Set entire file column to 1 for each EP
        for rank in range(8):
            tensor[ep_batch_idx, 14, rank, ep_files] = 1.0

    return tensor


# =============================================================================
# Training
# =============================================================================

def train_epoch(
    encoder: BoardEncoder,
    head: LinearMoveHead,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    writer: Optional[SummaryWriter] = None,
    log_interval: int = 100,
) -> Dict[str, float]:
    """Train for one epoch."""
    encoder.train()
    head.train()

    total_loss = 0.0
    correct_move = 0
    total_samples = 0
    num_batches = len(dataloader)

    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        # Move to device
        board = batch['board'].to(device)
        from_sq = batch['from_sq'].to(device)
        to_sq = batch['to_sq'].to(device)

        # GPU expansion from packed format
        if board.dim() == 2:  # Packed (N, 34) format
            board = expand_batch_gpu(board)

        # Target: linearized move index = from_sq * 64 + to_sq
        move_target = from_sq * 64 + to_sq

        # Forward
        board_emb = encoder(board)
        logits = head(board_emb)  # (batch, 4096)

        loss = F.cross_entropy(logits, move_target)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(head.parameters()),
            max_norm=1.0
        )
        optimizer.step()

        # Stats
        batch_size = board.size(0)
        total_loss += loss.item() * batch_size

        # Accuracy - predict move directly
        pred_move = logits.argmax(dim=-1)
        batch_correct = (pred_move == move_target).sum().item()
        batch_acc = batch_correct / batch_size
        correct_move += batch_correct
        total_samples += batch_size

        # Log progress
        if batch_idx > 0 and batch_idx % log_interval == 0:
            elapsed = time.time() - start_time
            samples_per_sec = total_samples / elapsed
            current_lr = scheduler.get_last_lr()[0]

            print(f"  Batch {batch_idx:5d}/{num_batches} | Loss: {loss.item():.4f} | "
                  f"Acc: {batch_acc:.3f} | "
                  f"LR: {current_lr:.2e} | "
                  f"{samples_per_sec:.0f} samples/s")

            if writer:
                step = epoch * len(dataloader) + batch_idx
                writer.add_scalar('Train/Loss', loss.item(), step)
                writer.add_scalar('Train/MoveAcc', batch_acc, step)
                writer.add_scalar('Train/LR', current_lr, step)

    # Step scheduler
    scheduler.step()

    # Epoch stats
    avg_loss = total_loss / total_samples
    move_acc = correct_move / total_samples

    return {
        'loss': avg_loss,
        'move_acc': move_acc,
    }


def evaluate(
    encoder: BoardEncoder,
    head: LinearMoveHead,
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """Evaluate on validation set."""
    encoder.eval()
    head.eval()

    total_loss = 0.0
    correct_move = 0
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            board = batch['board'].to(device)
            from_sq = batch['from_sq'].to(device)
            to_sq = batch['to_sq'].to(device)

            # GPU expansion from packed format
            if board.dim() == 2:
                board = expand_batch_gpu(board)

            # Target: linearized move index
            move_target = from_sq * 64 + to_sq

            board_emb = encoder(board)
            logits = head(board_emb)  # (batch, 4096)

            loss = F.cross_entropy(logits, move_target)

            batch_size = board.size(0)
            total_loss += loss.item() * batch_size

            pred_move = logits.argmax(dim=-1)
            correct_move += (pred_move == move_target).sum().item()
            total_samples += batch_size

    return {
        'loss': total_loss / total_samples,
        'move_acc': correct_move / total_samples,
    }


def save_checkpoint(
    encoder: BoardEncoder,
    head: LinearMoveHead,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
    args
):
    """Save checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'encoder_state_dict': encoder.state_dict(),
        'head_state_dict': head.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'metrics': metrics,
        'args': vars(args),
    }
    torch.save(checkpoint, save_path)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Train CNN + LinearMoveHead for chess')
    parser.add_argument('--data', type=str, required=True, help='Path to JSONL training data')
    parser.add_argument('--val-data', type=str, default=None, help='Path to JSONL validation data')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--save-dir', type=str, default='checkpoints/cnn', help='Checkpoint directory')
    parser.add_argument('--log-dir', type=str, default='runs/cnn', help='TensorBoard log directory')
    parser.add_argument('--model-size', type=str, default='small',
                        choices=['small', 'medium', 'large', 'xlarge'],
                        help='Model size preset')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--limit', type=int, default=None, help='Limit training examples')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='DataLoader workers (only used for JSONL input, ignored for .pt)')
    parser.add_argument('--log-interval', type=int, default=100, help='Log every N batches')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from (restores optimizer/scheduler)')
    parser.add_argument('--load-weights', type=str, default=None,
                        help='Load model weights only (fresh optimizer/scheduler)')
    args = parser.parse_args()

    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Run name for logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"cnn_{args.model_size}_{timestamp}"

    # Directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    logger = setup_logging(run_name)
    writer = SummaryWriter(os.path.join(args.log_dir, run_name))

    logger.info(f"Run: {run_name}")
    logger.info(f"Args: {args}")

    # Load data - detect format by extension
    is_preprocessed = args.data.endswith('.pt')

    if is_preprocessed:
        # Preprocessed binary format - GPU expansion in training loop
        train_dataset = PreprocessedDataset(args.data)
        num_workers = args.num_workers
        logger.info(f"Using preprocessed data (num_workers={num_workers})")
    else:
        # JSONL format - needs workers for CPU preprocessing
        train_examples = load_labeled_data(args.data, limit=args.limit)
        train_dataset = CNNDataset(train_examples)
        num_workers = args.num_workers
        logger.info(f"Using JSONL data (num_workers={num_workers})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = None
    if args.val_data:
        is_val_preprocessed = args.val_data.endswith('.pt')
        if is_val_preprocessed:
            val_dataset = PreprocessedDataset(args.val_data)
            val_num_workers = 0
        else:
            val_examples = load_labeled_data(args.val_data)
            val_dataset = CNNDataset(val_examples)
            val_num_workers = num_workers

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=val_num_workers,
            pin_memory=True
        )

    # Create model
    cfg = MODEL_CONFIGS.get(args.model_size, MODEL_CONFIGS['small'])
    encoder = BoardEncoder(
        d_model=cfg['d_model'],
        channels=cfg['cnn_channels'],
        output_dim=512  # Standard output dim
    ).to(device)

    head = LinearMoveHead(board_dim=512, hidden_dim=cfg['d_model']).to(device)

    # Count parameters
    encoder_params = sum(p.numel() for p in encoder.parameters())
    head_params = sum(p.numel() for p in head.parameters())
    total_params = encoder_params + head_params
    logger.info(f"Encoder params: {encoder_params:,}")
    logger.info(f"Head params: {head_params:,}")
    logger.info(f"Total params: {total_params:,}")

    # Optimizer and scheduler
    all_params = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # Resume or load weights
    start_epoch = 1
    best_move_acc = 0.0
    if args.resume:
        # Full resume: weights + optimizer + scheduler
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        old_args = checkpoint.get('args', {})

        # Check for mismatches that would cause issues
        if old_args.get('model_size') and old_args['model_size'] != args.model_size:
            logger.error(f"Model size mismatch: checkpoint is '{old_args['model_size']}', you specified '{args.model_size}'")
            sys.exit(1)

        if old_args.get('lr') is not None and old_args['lr'] != args.lr:
            logger.error(f"LR mismatch: checkpoint used --lr {old_args['lr']}, you specified --lr {args.lr}")
            logger.error("Use --load-weights instead of --resume to change LR")
            sys.exit(1)

        if old_args.get('epochs') and old_args['epochs'] != args.epochs:
            logger.warning(f"Epochs changed: {old_args['epochs']} → {args.epochs}, scheduler curve may be off")

        logger.info(f"Resuming from checkpoint: {args.resume}")
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        head.load_state_dict(checkpoint['head_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_move_acc = checkpoint['metrics'].get('move_acc', 0.0)
        logger.info(f"Resumed from epoch {checkpoint['epoch']}, best_acc={best_move_acc:.3f}")
    elif args.load_weights:
        # Warm start: weights only, fresh optimizer/scheduler
        logger.info(f"Loading weights from: {args.load_weights}")
        checkpoint = torch.load(args.load_weights, map_location=device, weights_only=False)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        head.load_state_dict(checkpoint['head_state_dict'])
        logger.info(f"Loaded weights from epoch {checkpoint['epoch']} (fresh optimizer/scheduler)")

    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")

        # Train
        train_metrics = train_epoch(
            encoder, head, train_loader, optimizer, scheduler,
            device, epoch, writer, args.log_interval,
        )

        logger.info(f"Train | Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['move_acc']:.3f}")

        # Validate
        if val_loader:
            val_metrics = evaluate(encoder, head, val_loader, device)
            logger.info(f"Val   | Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['move_acc']:.3f}")

            writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
            writer.add_scalar('Val/MoveAcc', val_metrics['move_acc'], epoch)

            current_acc = val_metrics['move_acc']
        else:
            current_acc = train_metrics['move_acc']

        # TensorBoard
        writer.add_scalar('Train/EpochLoss', train_metrics['loss'], epoch)

        # Save checkpoint
        save_path = os.path.join(args.save_dir, f'cnn_epoch_{epoch}.pt')
        save_checkpoint(encoder, head, optimizer, scheduler, epoch,
                        train_metrics, save_path, args)
        logger.info(f"Saved checkpoint: {save_path}")

        # Save best
        if current_acc > best_move_acc:
            best_move_acc = current_acc
            best_path = os.path.join(args.save_dir, 'cnn_best.pt')
            save_checkpoint(encoder, head, optimizer, scheduler, epoch,
                            train_metrics, best_path, args)
            logger.info(f"New best! Move accuracy: {best_move_acc:.3f}")

    writer.close()
    logger.info(f"\nTraining complete. Best move accuracy: {best_move_acc:.3f}")


if __name__ == '__main__':
    main()

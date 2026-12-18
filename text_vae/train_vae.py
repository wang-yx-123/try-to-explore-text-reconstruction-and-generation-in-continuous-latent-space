from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / 'text_vqgan'
sys.path.insert(0, str(LEGACY))
from data import EOS, PAD, read_jsonl, sha256, write_json
sys.path.pop(0)

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from vae_model import TextVAE, VAEConfig, gaussian_kl, sample_latent, vae_losses

DATASETS = {
    'zh': ('zh_opus100', 'zh_opus100_reconstruction', 'zh_opus100_control', 'zh_opus100_gan'),
    'en': ('en_opus100', 'en_opus100_reconstruction', 'en_opus100_control', 'en_opus100_gan'),
    'fr': ('fr_books', 'fr_reconstruction', 'fr_control', 'fr_gan'),
}
SPLITS = ('train', 'validation', 'test')
SEED = 42
BATCH = 32
VAL_LIMIT = 256
VAL_SEEDS = (30517, 30518)
BETA = 0.02
BETA_WARMUP = 800
PHASES = ((2400, 6e-4, 50, 300), (800, 2e-4, 20, 200))


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def identify(dataset: Path) -> dict[str, str]:
    return {file: sha256(dataset / file) for file in ('tokenizer.json', *(f'{s}.jsonl' for s in SPLITS))}


def load_data(language: str):
    folder, *legacy_runs = DATASETS[language]
    dataset = LEGACY / 'data' / folder
    identity = identify(dataset)
    manifest = read_json(dataset / 'manifest.json')
    if identity != {file: manifest['files_sha256'][file] for file in identity}:
        raise ValueError(f'Dataset does not match its manifest: {dataset}')
    for name in legacy_runs:
        historical = LEGACY / 'runs' / name
        if identity != read_json(historical / 'run.json')['dataset_identity']:
            raise ValueError(f'Dataset differs from historical run: {historical}')
    tokenizer = Tokenizer.from_file(str(dataset / 'tokenizer.json'))
    rows = {split: read_jsonl(dataset / f'{split}.jsonl') for split in SPLITS}
    if manifest['counts'] != {split: len(records) for split, records in rows.items()}:
        raise ValueError(f'Dataset sizes do not match manifest: {dataset}')
    if tokenizer.token_to_id('[EOS]') != EOS or tokenizer.token_to_id('[PAD]') != PAD:
        raise ValueError(f'Unexpected special token ids: {dataset}')
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size != manifest['vocab_size']:
        raise ValueError(f'Tokenizer vocabulary differs from manifest: {dataset}')
    audit = {
        'directory': str(dataset), 'dataset_identity': identity, 'dataset_name': manifest['dataset'],
        'data_revision': manifest['revision'], 'counts': manifest['counts'],
        'tokens_including_eos': {s: sum(len(row['ids']) for row in r) for s, r in rows.items()},
        'previous_run_dataset_identity_verified': legacy_runs,
    }
    return rows, tokenizer, VAEConfig(vocab_size=vocab_size, max_length=manifest['max_length']), audit


def padded(records: list[dict], max_length: int) -> torch.Tensor:
    return torch.tensor([r['ids'] + [PAD] * (max_length - len(r['ids'])) for r in records], dtype=torch.long)


def set_seed():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def atomic_checkpoint(path: Path, model: TextVAE, metadata: dict):
    temporary = path.with_suffix('.tmp')
    torch.save({'model': model.state_dict(), 'config': asdict(model.config), **metadata}, temporary)
    temporary.replace(path)


def load_model(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = TextVAE(VAEConfig(**checkpoint['config'])).to(device)
    model.load_state_dict(checkpoint['model'])
    return model, checkpoint


@torch.inference_mode()
def validate(model: TextVAE, ids: torch.Tensor) -> dict:
    model.eval()
    generators = [make_generator(ids.device, seed) for seed in VAL_SEEDS]
    sample_ce, mean_ce, kl = 0.0, 0.0, 0.0
    for batch in ids.split(BATCH):
        mu, logvar, valid = model.encode(batch)
        targets = batch.flatten()
        kl += (gaussian_kl(mu, logvar) * valid).sum().item()
        mean_ce += F.cross_entropy(model.decode(mu, valid).flatten(0, 1), targets,
                                   ignore_index=PAD, reduction='sum').item()
        for generator in generators:
            logits = model.decode(sample_latent(mu, logvar, generator), valid)
            sample_ce += F.cross_entropy(logits.flatten(0, 1), targets,
                                         ignore_index=PAD, reduction='sum').item()
    total_tokens = ids.ne(PAD).sum().item()
    metrics = {
        'sample_ce_nats_per_token': sample_ce / (len(generators) * total_tokens),
        'mean_ce_nats_per_token': mean_ce / total_tokens,
        'kl_nats_per_token': kl / total_tokens,
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError('Validation produced a nonfinite metric.')
    model.train()
    return metrics


def record(history, payload: dict):
    line = json.dumps(payload, allow_nan=False)
    print(line, file=history, flush=True)
    print(line, flush=True)


def train(language: str, directory: Path, device: torch.device):
    rows, tokenizer, config, audit = load_data(language)
    for split, records in rows.items():
        encoded = tokenizer.encode_batch([row['text'] for row in records], add_special_tokens=False)
        for index, (row, tokens) in enumerate(zip(records, encoded, strict=True)):
            if (tokens.ids + [EOS] != row['ids'] or not 1 <= len(row['ids']) <= config.max_length
                    or PAD in row['ids'] or tokenizer.decode(tokens.ids) != row['text']):
                raise ValueError(f'Invalid tokenization at {language}/{split}:{index}')
    train_ids = padded(rows['train'], config.max_length)
    validation_ids = padded(rows['validation'][:VAL_LIMIT], config.max_length).to(device)
    directory.mkdir(parents=True, exist_ok=False)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    set_seed()
    model = TextVAE(config).to(device)
    provenance = {
        'language': language, 'config': asdict(config), 'data': audit, 'seed': SEED,
        'batch_size': BATCH, 'gradient_accumulation': 1, 'parameters': model.parameter_counts(),
        'sampling': 'uniform with replacement; sampler reset to the same seed for each phase',
        'optimizer': 'AdamW', 'betas': [0.9, 0.95], 'weight_decay': 0.01, 'grad_norm_clip': 1.0,
        'lr_min_factor': 0.2, 'beta': BETA, 'beta_warmup_steps': BETA_WARMUP,
        'phases': [{'steps': n, 'peak_lr': lr, 'lr_warmup_steps': warmup, 'eval_every': every}
                   for n, lr, warmup, every in PHASES],
        'validation_sentences': len(validation_ids), 'validation_seeds': VAL_SEEDS,
        'selection': 'phase 1: lowest validation sampled CE; phase 2: terminal weights',
        'dtype': 'float32', 'device': str(device), 'torch': str(torch.__version__),
        'cuda_build': torch.version.cuda, 'tokenizers': __import__('tokenizers').__version__,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'source_sha256': {str(p): sha256(p) for p in (Path(__file__), ROOT / 'vae_model.py', LEGACY / 'data.py')},
    }
    write_json(directory / 'run.json', provenance)
    completed = 0
    best = math.inf
    best_step = 0
    parent_hash = None
    start = time.perf_counter()
    with (directory / 'history.jsonl').open('x', encoding='utf-8', newline='\n') as history:
        for phase, (steps, lr, warmup, eval_every) in enumerate(PHASES, 1):
            if phase == 2:
                parent_path = directory / 'stage1_best.pt'
                parent = torch.load(parent_path, map_location='cpu', weights_only=True)
                model.load_state_dict(parent['model'])
                parent_hash = sha256(parent_path)
                set_seed()
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
            sampler = torch.Generator().manual_seed(SEED)
            for step in range(1, steps + 1):
                factor = min(1.0, step / warmup) * (0.2 + 0.4 * (1.0 + math.cos(math.pi * step / steps)))
                for group in optimizer.param_groups:
                    group['lr'] = lr * factor
                completed += 1
                beta = BETA * min(1.0, completed / BETA_WARMUP)
                chosen = torch.randint(len(train_ids), (BATCH,), generator=sampler)
                ids = train_ids[chosen].to(device)
                optimizer.zero_grad(set_to_none=True)
                ce, kl = vae_losses(model, ids)
                loss = ce + beta * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step % 200 == 0 or step == steps:
                    record(history, {'phase': phase, 'step': completed, 'phase_step': step,
                                     'ce': ce.item(), 'kl': kl.item(), 'loss': loss.item(), 'beta': beta,
                                     'lr': lr * factor, 'elapsed_seconds': time.perf_counter() - start})
                if step % eval_every == 0 or step == steps:
                    validation = validate(model, validation_ids)
                    record(history, {'phase': phase, 'step': completed, 'phase_step': step, 'validation': validation})
                    metadata = {'language': language, 'step': completed, 'seed': SEED, 'validation': validation,
                                'dataset_identity': audit['dataset_identity'], 'parent_checkpoint_sha256': parent_hash}
                    if phase == 1 and validation['sample_ce_nats_per_token'] < best:
                        best = validation['sample_ce_nats_per_token']
                        best_step = completed
                        atomic_checkpoint(directory / 'stage1_best.pt', model, metadata)
                    if phase == 2 and step == steps:
                        atomic_checkpoint(directory / 'final.pt', model, {**metadata, 'stage1_best_step': best_step})
            del optimizer
    summary = {'completed_updates': completed, 'stage1_best_step': best_step,
               'stage1_best_validation_sample_ce': best, 'last_validation': validation,
               'elapsed_seconds': time.perf_counter() - start,
               'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
               'final_checkpoint_sha256': sha256(directory / 'final.pt')}
    write_json(directory / 'summary.json', summary)
    print(json.dumps({'language': language, **summary}), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Train a token-level Gaussian text VAE on the original VQ datasets.')
    parser.add_argument('--languages', nargs='+', choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    for language in args.languages:
        train(language, args.output.resolve() / language, device)


if __name__ == '__main__':
    main()

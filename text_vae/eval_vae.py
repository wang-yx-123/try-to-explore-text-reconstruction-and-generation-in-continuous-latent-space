from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch
from torch.nn import functional as F

from train_vae import (
    BATCH, DATASETS, EOS, LEGACY, PAD, load_data, load_model, make_generator, padded,
    read_json, read_jsonl, sha256, write_json,
)
from data import write_jsonl
from vae_model import gaussian_kl, sample_latent

DRAW_SEEDS = tuple(range(2026120601, 2026120609))


def edit_distance(reference: str, prediction: str) -> int:
    if reference == prediction:
        return 0
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    row = list(range(len(prediction) + 1))
    for i, left in enumerate(reference, 1):
        next_row = [i]
        for j, right in enumerate(prediction, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (left != right)))
        row = next_row
    return row[-1]


def text_from_ids(ids: list[int], tokenizer) -> str:
    tokens = []
    for token in ids:
        if token in (PAD, EOS):
            break
        tokens.append(token)
    return tokenizer.decode(tokens, skip_special_tokens=True)


@dataclass
class TextTally:
    sentences: int = 0
    exact_sentences: int = 0
    reference_characters: int = 0
    character_edits: int = 0
    sentences_with_replacement_character: int = 0

    def add(self, original: str, reconstruction: str) -> int:
        distance = edit_distance(original, reconstruction)
        self.sentences += 1
        self.exact_sentences += int(distance == 0)
        self.reference_characters += len(original)
        self.character_edits += distance
        self.sentences_with_replacement_character += int('\ufffd' in reconstruction)
        return distance

    def metrics(self) -> dict:
        return {**asdict(self), 'exact_match': self.exact_sentences / self.sentences,
                'character_error_rate': self.character_edits / self.reference_characters}


@dataclass
class ReconstructionTally:
    text: TextTally
    target_tokens: int = 0
    correct_tokens: int = 0
    cross_entropy_sum: float = 0.0

    def add(self, logits, ids, valid, references, tokenizer):
        predictions = logits.argmax(-1)
        self.target_tokens += valid.sum().item()
        self.correct_tokens += ((predictions == ids) & valid).sum().item()
        self.cross_entropy_sum += F.cross_entropy(logits.flatten(0, 1), ids.flatten(),
                                                   ignore_index=PAD, reduction='sum').item()
        results = []
        for predicted_ids, row in zip(predictions.tolist(), references, strict=True):
            reconstruction = text_from_ids(predicted_ids, tokenizer)
            edits = self.text.add(row['text'], reconstruction)
            results.append({'text': reconstruction, 'character_edits': edits})
        return results

    def metrics(self) -> dict:
        return {**self.text.metrics(), 'target_tokens_including_eos': self.target_tokens,
                'correct_tokens': self.correct_tokens, 'token_accuracy': self.correct_tokens / self.target_tokens,
                'cross_entropy_nats_per_token': self.cross_entropy_sum / self.target_tokens}


class PosteriorTally:
    def __init__(self, latent_dim: int):
        self.slots = 0
        self.mu_sum = torch.zeros(latent_dim, dtype=torch.float64)
        self.mu_square_sum = torch.zeros_like(self.mu_sum)
        self.variance_sum = torch.zeros_like(self.mu_sum)
        self.kl_sum = 0.0

    def add(self, mu: torch.Tensor, logvar: torch.Tensor, valid: torch.Tensor):
        means = mu[valid].cpu().double()
        logvars = logvar[valid].cpu().double()
        self.slots += len(means)
        self.mu_sum += means.sum(0)
        self.mu_square_sum += means.square().sum(0)
        self.variance_sum += logvars.exp().sum(0)
        self.kl_sum += gaussian_kl(means, logvars).sum().item()

    def statistics(self) -> dict:
        mean = self.mu_sum / self.slots
        expected_variance = self.variance_sum / self.slots
        mean_variance = (self.mu_square_sum / self.slots - mean.square()).clamp_min(0)
        aggregate_variance = expected_variance + mean_variance
        coordinates = {
            'aggregate_mean': mean.tolist(),
            'expected_conditional_variance': expected_variance.tolist(),
            'variance_of_conditional_mean': mean_variance.tolist(),
            'aggregate_variance': aggregate_variance.tolist(),
        }
        if not all(math.isfinite(v) for values in coordinates.values() for v in values):
            raise ValueError('Nonfinite posterior moments')
        return {
            'valid_slots_including_eos': self.slots,
            'mean_kl_to_standard_normal_nats_per_slot': self.kl_sum / self.slots,
            'coordinates_1_to_64': coordinates,
            'coordinate_summary': {
                key: {'average': fmean(values), 'min': min(values), 'max': max(values)}
                for key, values in coordinates.items()
            },
        }


@torch.inference_mode()
def evaluate_split(model, rows, tokenizer, device, with_reconstructions: bool):
    model.eval()
    tally = PosteriorTally(model.config.latent_dim)
    ids_all = padded(rows, model.config.max_length)
    generators = [make_generator(device, seed) for seed in DRAW_SEEDS] if with_reconstructions else []
    mean_result = ReconstructionTally(TextTally())
    draw_results = [ReconstructionTally(TextTally()) for _ in generators]
    examples = []
    for start in range(0, len(rows), BATCH):
        ids = ids_all[start:start + BATCH].to(device)
        mu, logvar, valid = model.encode(ids)
        tally.add(mu, logvar, valid)
        if start == 0:
            conditional_example = {'source_id': rows[0]['source_id'], 'original': rows[0]['text'],
                                   'token_position_1_based': 1, 'token_id': rows[0]['ids'][0],
                                   'mean': mu[0, 0].cpu().tolist(), 'variance': logvar[0, 0].cpu().double().exp().tolist()}
        if with_reconstructions:
            refs = rows[start:start + BATCH]
            means = mean_result.add(model.decode(mu, valid), ids, valid, refs, tokenizer)
            draws = [result.add(model.decode(sample_latent(mu, logvar, generator), valid), ids, valid,
                                refs, tokenizer) for result, generator in zip(draw_results, generators, strict=True)]
            for i, ref in enumerate(refs):
                examples.append({'test_index_1_based': start + i + 1, 'source_id': ref['source_id'],
                                 'original': ref['text'], 'input_tokens_including_eos': len(ref['ids']),
                                 'posterior_mean': means[i], 'posterior_draws': [draw[i] for draw in draws]})
    posterior = {'sentences': len(rows), **tally.statistics(), 'conditional_example': conditional_example}
    if not with_reconstructions:
        return posterior, None, examples
    draws = [{'seed': seed, **result.metrics()} for seed, result in zip(DRAW_SEEDS, draw_results, strict=True)]
    keys = ('token_accuracy', 'exact_match', 'character_error_rate', 'cross_entropy_nats_per_token')
    combined = {key: fmean(result[key] for result in draws) for key in keys}
    combined['exact_sentences'] = sum(result['exact_sentences'] for result in draws)
    combined['sentence_evaluations'] = len(DRAW_SEEDS) * len(rows)
    combined['per_draw_range'] = {key: [min(d[key] for d in draws), max(d[key] for d in draws)] for key in keys}
    reconstruction = {'posterior_mean': mean_result.metrics(), 'posterior_sample_average': combined, 'posterior_draws': draws}
    return posterior, reconstruction, examples


def add_historical(language: str, examples: list[dict], identity: dict, target_tokens: int) -> dict:
    comparison = {}
    for label, name in zip(('vq', 'vq_gan'), DATASETS[language][2:], strict=True):
        historical = LEGACY / 'runs' / name
        metrics_file = historical / 'test' / 'metrics.json'
        outputs_file = historical / 'test' / 'reconstructions.jsonl'
        metrics = read_json(metrics_file)
        rows = read_jsonl(outputs_file)
        run = read_json(historical / 'run.json')
        if (metrics['dataset_identity'] != identity or metrics['target_tokens_including_eos'] != target_tokens
                or metrics['split'] != 'test' or metrics['sentences'] != len(examples)
                or metrics['checkpoint_sha256'] != sha256(historical / 'best.pt')):
            raise ValueError(f'Historical metrics do not match the test set or checkpoint: {historical}')
        tally = TextTally()
        for new, old in zip(examples, rows, strict=True):
            if (new['source_id'], new['original']) != (old['source_id'], old['original']):
                raise ValueError(f'Historical output is misaligned: {outputs_file}')
            edits = tally.add(old['original'], old['reconstruction'])
            if old['exact'] != (edits == 0):
                raise ValueError(f'Historical exact match disagrees with text: {outputs_file}')
            new[label] = {'text': old['reconstruction'], 'character_edits': edits}
        scored = tally.metrics()
        for key in ('exact_match', 'character_error_rate'):
            if not math.isclose(scored[key], metrics[key]):
                raise ValueError(f'Historical text metrics disagree with stored results: {metrics_file}')
        comparison[label] = {**scored, 'token_accuracy': metrics['token_accuracy'],
                             'cross_entropy_nats_per_token': metrics['cross_entropy_nats'],
                             'phase2_checkpoint_step': metrics['checkpoint_step'], 'parameters': run['parameters'],
                             'run_directory': str(historical), 'metrics_sha256': sha256(metrics_file),
                             'outputs_sha256': sha256(outputs_file), 'checkpoint_sha256': metrics['checkpoint_sha256']}
    return comparison


def evaluate(language: str, run_dir: Path, device: torch.device):
    rows, tokenizer, _, audit = load_data(language)
    directory = run_dir / language
    checkpoint_path = directory / 'final.pt'
    summary = read_json(directory / 'summary.json')
    checkpoint_hash = sha256(checkpoint_path)
    if checkpoint_hash != summary['final_checkpoint_sha256']:
        raise ValueError(f'Checkpoint differs from training summary: {checkpoint_path}')
    model, checkpoint = load_model(checkpoint_path, device)
    if (checkpoint['dataset_identity'] != audit['dataset_identity'] or checkpoint['language'] != language
            or checkpoint['step'] != summary['completed_updates']):
        raise ValueError(f'Checkpoint metadata disagrees with run: {checkpoint_path}')
    posterior = {'checkpoint_step': checkpoint['step'], 'checkpoint_sha256': checkpoint_hash}
    for split in ('train', 'test'):
        posterior[split], metrics, examples = evaluate_split(model, rows[split], tokenizer, device, split == 'test')
        if posterior[split]['valid_slots_including_eos'] != audit['tokens_including_eos'][split]:
            raise ValueError(f'Unexpected posterior slot count: {language}/{split}')
    test_metrics = {
        'language': language, 'checkpoint_step': checkpoint['step'], 'checkpoint_sha256': checkpoint_hash,
        'dataset_identity': audit['dataset_identity'], 'split': 'test', 'sentences': len(rows['test']),
        'target_tokens_including_eos': audit['tokens_including_eos']['test'], 'batch_size': BATCH,
        'sampling': 'eight independent latent draws per sentence followed by greedy token decoding',
        'reconstructions': metrics,
        'historical': add_historical(language, examples, audit['dataset_identity'], audit['tokens_including_eos']['test']),
    }
    output = directory / 'evaluation'
    output.mkdir(exist_ok=False)
    write_json(output / 'metrics.json', test_metrics)
    write_json(output / 'posterior_statistics.json', posterior)
    write_jsonl(output / 'reconstructions.jsonl', examples)
    print(language, 'posterior mean', metrics['posterior_mean'], flush=True)
    print(language, 'posterior draws', metrics['posterior_sample_average'], flush=True)


def main():
    parser = argparse.ArgumentParser(description='Evaluate reconstruction and Gaussian posteriors on the original splits.')
    parser.add_argument('--languages', nargs='+', choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    for language in args.languages:
        evaluate(language, args.run.resolve(), torch.device(args.device))


if __name__ == '__main__':
    main()

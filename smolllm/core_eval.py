"""
CORE metric evaluation for smolllm models.

Adapted from nanochat's core_eval implementation. Evaluates in-context learning
accuracy on a set of multiple choice, schema, and language modeling tasks.
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml
from jinja2 import Template

from smolllm.model import GPT
from smolllm.tokenizer import TiktokenTokenizer

# URL for the evaluation bundle (same as nanochat)
EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"


def download_eval_bundle(cache_dir: Path) -> Path:
    """Download and extract the eval bundle if not already present."""
    eval_bundle_dir = cache_dir / "eval_bundle"

    if eval_bundle_dir.exists():
        return eval_bundle_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "eval_bundle.zip"

    # Download if needed
    if not zip_path.exists():
        import urllib.request
        print(f"Downloading eval bundle from {EVAL_BUNDLE_URL}...")
        urllib.request.urlretrieve(EVAL_BUNDLE_URL, zip_path)

    # Extract
    print(f"Extracting eval bundle...")
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(tmpdir)
        extracted_bundle_dir = Path(tmpdir) / "eval_bundle"
        shutil.move(str(extracted_bundle_dir), str(eval_bundle_dir))

    print(f"Eval bundle extracted to {eval_bundle_dir}")
    return eval_bundle_dir


# -----------------------------------------------------------------------------
# Prompt rendering utilities — templates cached at module level

_MC_TEMPLATE = Template("""{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""")

_SCHEMA_TEMPLATE = Template("""{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""")

_LM_TEMPLATE = Template("""{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""")


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question."""
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [_MC_TEMPLATE.render(choice=choice, **context) for choice in item['choices']]
    return prompts


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question."""
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [_SCHEMA_TEMPLATE.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompt for a language modeling task."""
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompt_without = _LM_TEMPLATE.render(include_continuation=False, **context)
    prompt_with = _LM_TEMPLATE.render(include_continuation=True, **context)
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction='left'):
    """Find the length of the common prefix or suffix across token sequences."""
    min_len = min(len(seq) for seq in token_sequences)
    indices = {
        'left': range(min_len),
        'right': range(-1, -min_len-1, -1)
    }[direction]
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id):
    """Stack up a list of token sequences, pad to longest on the right."""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def batch_sequences_mc(tokenizer: TiktokenTokenizer, prompts: list[str]):
    """Batch sequences for multiple choice tasks."""
    tokens = [tokenizer.encode(p) for p in prompts]
    answer_start_idx = find_common_length(tokens, direction='left')
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer: TiktokenTokenizer, prompts: list[str]):
    """Batch sequences for schema tasks."""
    tokens = [tokenizer.encode(p) for p in prompts]
    suffix_length = find_common_length(tokens, direction='right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer: TiktokenTokenizer, prompts: list[str]):
    """Batch sequences for language modeling tasks."""
    tokens = [tokenizer.encode(p) for p in prompts]
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    return [tokens_with], [start_idx], [end_idx]


@torch.no_grad()
def forward_model(
    model: GPT,
    input_ids: torch.Tensor,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Take BxT tensor of token ids, return BxT tensor of losses and argmax predictions.
    The last column of losses is set to nan because we don't have autoregressive targets there.
    """
    batch_size, seq_len = input_ids.size()
    # Pass input_ids as targets to get logits for all positions
    # (without targets, model only returns last-position logits for inference)
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):
        outputs, _ = model(input_ids, input_ids)  # GPT returns (logits, loss)
    # Roll the tensor to the left by one position to get the (autoregressive) target ids
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    # Calculate cross entropy at all positions
    losses = torch.nn.functional.cross_entropy(
        outputs.view(batch_size * seq_len, -1),
        target_ids.view(batch_size * seq_len),
        reduction='none'
    ).view(batch_size, seq_len)
    # Set the last column to be nan because there is no autoregressive loss there
    losses[:, -1] = float('nan')
    # Get the argmax predictions at each position
    predictions = outputs.argmax(dim=-1)
    return losses, predictions


@torch.no_grad()
def evaluate_example(
    idx: int,
    model: GPT,
    tokenizer: TiktokenTokenizer,
    data: list[dict],
    device: torch.device,
    task_meta: dict,
    max_seq_len: int,
) -> bool:
    """Evaluate a single example, return True if correct, False otherwise."""
    item = data[idx]
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    # Sample few-shot examples (excluding current item)
    fewshot_examples = []
    if num_fewshot > 0:
        rng = random.Random(1234 + idx)
        available_indices = [i for i in range(len(data)) if i != idx]
        fewshot_indices = rng.sample(available_indices, min(num_fewshot, len(available_indices)))
        fewshot_examples = [data[i] for i in fewshot_indices]

    # Render prompts and batch sequences based on task type
    if task_type == 'multiple_choice':
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == 'schema':
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == 'language_modeling':
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Truncate sequences to max length and adjust indices
    new_tokens, new_start_idxs, new_end_idxs = [], [], []
    for t, s, e in zip(tokens, start_idxs, end_idxs):
        if len(t) > max_seq_len:
            num_to_crop = len(t) - max_seq_len
            new_tokens.append(t[-max_seq_len:])
            new_start_idxs.append(max(0, s - num_to_crop))
            new_end_idxs.append(e - num_to_crop)
        else:
            new_tokens.append(t)
            new_start_idxs.append(s)
            new_end_idxs.append(e)
    tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

    # Stack up all the sequences into a batch (use 0 as pad token)
    pad_token_id = 0
    input_ids = stack_sequences(tokens, pad_token_id)
    input_ids = input_ids.to(device)

    # Forward the model
    losses, predictions = forward_model(model, input_ids)

    # Check if predictions are correct
    if task_type == 'language_modeling':
        si = start_idxs[0]
        ei = end_idxs[0]
        predicted_tokens = predictions[0, si-1:ei-1]
        actual_tokens = input_ids[0, si:ei]
        is_correct = torch.all(predicted_tokens == actual_tokens).item()
    elif task_type in ['multiple_choice', 'schema']:
        mean_losses = [losses[i, si-1:ei-1].mean().item()
                        for i, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
        pred_idx = mean_losses.index(min(mean_losses))
        is_correct = pred_idx == item['gold']
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    return is_correct


def preprocess_task(
    tokenizer: TiktokenTokenizer,
    data: list[dict],
    task_meta: dict,
    max_seq_len: int,
) -> tuple[list[dict], list[list[int]], list[int], list[int]]:
    """Preprocess ALL examples in a task upfront on CPU.

    Returns:
        examples_meta: list of dicts with keys:
            example_idx, task_type, gold, num_sequences, flat_offset, start_indices, end_indices
        flat_tokens: flat list of all token sequences across all examples
        flat_start_indices: start index for each sequence in flat_tokens
        flat_end_indices: end index for each sequence in flat_tokens
    """
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    # --- Phase 1: Collect all prompts and metadata ---
    # Precompute full_indices once (avoids per-example list comprehension)
    full_indices = list(range(len(data)))

    # Per-example metadata accumulated during prompt rendering
    # Each entry: (num_prompts, gold, prompt_group_type)
    # prompt_group_type: 'mc', 'schema', or 'lm'
    example_info = []
    all_prompts: list[str] = []

    for idx in range(len(data)):
        item = data[idx]

        # Sample few-shot examples (same RNG as evaluate_example)
        fewshot_examples = []
        if num_fewshot > 0:
            rng = random.Random(1234 + idx)
            available_indices = full_indices[:idx] + full_indices[idx + 1:]
            fewshot_indices = rng.sample(available_indices, min(num_fewshot, len(available_indices)))
            fewshot_examples = [data[i] for i in fewshot_indices]

        # Render prompts based on task type
        if task_type == 'multiple_choice':
            prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        elif task_type == 'schema':
            prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        elif task_type == 'language_modeling':
            prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        prompt_offset = len(all_prompts)
        all_prompts.extend(prompts)
        example_info.append((idx, len(prompts), item.get('gold', None), prompt_offset))

    # --- Phase 2: Batch tokenize all prompts at once ---
    if all_prompts:
        if hasattr(tokenizer, 'encode_ordinary_batch'):
            all_tokens = tokenizer.encode_ordinary_batch(all_prompts)
        elif hasattr(tokenizer, 'encode_batch'):
            all_tokens = tokenizer.encode_batch(all_prompts)
        else:
            all_tokens = [tokenizer.encode(p) for p in all_prompts]
    else:
        all_tokens = []

    # --- Phase 3: Distribute tokenized results per-example ---
    examples_meta = []
    flat_tokens = []
    flat_start_indices = []
    flat_end_indices = []

    for idx, num_prompts, gold, prompt_offset in example_info:
        tokens = all_tokens[prompt_offset:prompt_offset + num_prompts]

        # Compute start/end indices (same logic as batch_sequences_mc/schema/lm)
        if task_type == 'multiple_choice':
            answer_start_idx = find_common_length(tokens, direction='left')
            start_idxs = [answer_start_idx] * num_prompts
            end_idxs = [len(t) for t in tokens]
        elif task_type == 'schema':
            suffix_length = find_common_length(tokens, direction='right')
            end_idxs = [len(t) for t in tokens]
            start_idxs = [ei - suffix_length for ei in end_idxs]
        elif task_type == 'language_modeling':
            tokens_without, tokens_with = tokens
            start_idx, end_idx = len(tokens_without), len(tokens_with)
            assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
            assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
            tokens = [tokens_with]
            start_idxs = [start_idx]
            end_idxs = [end_idx]

        # Truncate sequences to max length and adjust indices
        new_tokens, new_start_idxs, new_end_idxs = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_seq_len:
                num_to_crop = len(t) - max_seq_len
                new_tokens.append(t[-max_seq_len:])
                new_start_idxs.append(max(0, s - num_to_crop))
                new_end_idxs.append(e - num_to_crop)
            else:
                new_tokens.append(t)
                new_start_idxs.append(s)
                new_end_idxs.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

        flat_offset = len(flat_tokens)
        num_sequences = len(tokens)

        examples_meta.append({
            'example_idx': idx,
            'task_type': task_type,
            'gold': gold,
            'num_sequences': num_sequences,
            'flat_offset': flat_offset,
            'start_indices': start_idxs,
            'end_indices': end_idxs,
        })

        flat_tokens.extend(tokens)
        flat_start_indices.extend(start_idxs)
        flat_end_indices.extend(end_idxs)

    return examples_meta, flat_tokens, flat_start_indices, flat_end_indices


def create_batches(
    flat_tokens: list[list[int]],
    block_size: int,
    eval_batch_size: int = 64,
) -> tuple[list[torch.Tensor], list[int]]:
    """Create fixed-shape (eval_batch_size, block_size) batches from flat token sequences.

    Sequences are sorted by length to minimize padding waste. A sort-order mapping
    is returned so results can be mapped back to original indices.

    Returns:
        batches: list of (eval_batch_size, block_size) tensors
        sort_order: list mapping sorted index -> original flat index
    """
    if not flat_tokens:
        return [], []

    # Sort by length (stable sort preserves relative order for equal lengths)
    sort_order = sorted(range(len(flat_tokens)), key=lambda i: len(flat_tokens[i]))

    # Create padded batches using numpy (fast C-level fill, zero-copy to torch)
    pad_token_id = 0
    batches = []

    for batch_start in range(0, len(sort_order), eval_batch_size):
        batch_indices = sort_order[batch_start:batch_start + eval_batch_size]

        buf = np.zeros((eval_batch_size, block_size), dtype=np.int64)
        # pad_token_id is 0, so np.zeros already fills with pad value
        for i, orig_idx in enumerate(batch_indices):
            seq = flat_tokens[orig_idx]
            seq_len = min(len(seq), block_size)
            buf[i, :seq_len] = seq[:seq_len]

        batches.append(torch.from_numpy(buf))

    return batches, sort_order


@torch.no_grad()
def batched_forward(
    model: GPT,
    batches: list[torch.Tensor],
    device: torch.device,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run forward_model on each batch, collecting losses and predictions on GPU.

    Returns:
        all_losses: list of (B, T) loss tensors, one per batch
        all_predictions: list of (B, T) prediction tensors, one per batch
    """
    all_losses = []
    all_predictions = []

    for batch in batches:
        batch = batch.to(device)
        losses, predictions = forward_model(model, batch, device_type, amp_dtype)
        all_losses.append(losses)
        all_predictions.append(predictions)

    return all_losses, all_predictions


def compute_task_correctness(
    examples_meta: list[dict],
    all_losses: list[torch.Tensor],
    all_predictions: list[torch.Tensor],
    flat_tokens: list[list[int]],
    sort_order: list[int],
    eval_batch_size: int,
    device: torch.device,
) -> int:
    """Compute correctness for all examples using batched forward results.

    Uses the sort_order mapping to look up each sequence's losses/predictions
    from the batched results.

    Returns:
        Number of correct examples.
    """
    if not examples_meta:
        return 0

    # Build reverse mapping: original flat index -> (batch_idx, position_in_batch)
    reverse_map = {}
    for sorted_pos, orig_idx in enumerate(sort_order):
        batch_idx = sorted_pos // eval_batch_size
        pos_in_batch = sorted_pos % eval_batch_size
        reverse_map[orig_idx] = (batch_idx, pos_in_batch)

    correct = 0

    # Collect all MC/schema mean-loss tensors on GPU for a single transfer
    mc_loss_tensors: list[torch.Tensor] = []
    # Track (example_index_in_meta, num_sequences) for each MC/schema example
    mc_example_info: list[tuple[int, int]] = []

    for meta_i, meta in enumerate(examples_meta):
        task_type = meta['task_type']
        gold = meta['gold']
        num_sequences = meta['num_sequences']
        flat_offset = meta['flat_offset']
        start_indices = meta['start_indices']
        end_indices = meta['end_indices']

        if task_type == 'language_modeling':
            # LM: single sequence, compare predicted tokens to actual
            orig_flat_idx = flat_offset
            batch_idx, pos = reverse_map[orig_flat_idx]
            predictions = all_predictions[batch_idx]

            si = start_indices[0]
            ei = end_indices[0]

            predicted_tokens = predictions[pos, si-1:ei-1]
            # Reconstruct actual tokens from flat_tokens
            actual_tokens = torch.tensor(
                flat_tokens[orig_flat_idx][si:ei], dtype=torch.long, device=device
            )
            is_correct = torch.all(predicted_tokens == actual_tokens).item()
            if is_correct:
                correct += 1

        elif task_type in ['multiple_choice', 'schema']:
            # Collect mean-loss tensors on GPU (no .item() yet)
            mc_example_info.append((meta_i, num_sequences))
            for seq_i in range(num_sequences):
                orig_flat_idx = flat_offset + seq_i
                batch_idx, pos = reverse_map[orig_flat_idx]
                losses_batch = all_losses[batch_idx]

                si = start_indices[seq_i]
                ei = end_indices[seq_i]

                mc_loss_tensors.append(losses_batch[pos, si-1:ei-1].mean())
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

    # Single GPU→CPU sync for all MC/schema mean losses
    if mc_loss_tensors:
        all_mean_losses = torch.stack(mc_loss_tensors).tolist()
        loss_offset = 0
        for meta_i, num_sequences in mc_example_info:
            meta = examples_meta[meta_i]
            mean_losses = all_mean_losses[loss_offset:loss_offset + num_sequences]
            loss_offset += num_sequences
            pred_idx = mean_losses.index(min(mean_losses))
            if pred_idx == meta['gold']:
                correct += 1

    return correct


def evaluate_task(
    model: GPT,
    tokenizer: TiktokenTokenizer,
    data: list[dict],
    device: torch.device,
    task_meta: dict,
    max_seq_len: int,
    eval_batch_size: int = 64,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Evaluate a single task using batched forward passes and return accuracy."""
    # 1. Preprocess all examples
    examples_meta, flat_tokens, flat_start_indices, flat_end_indices = preprocess_task(
        tokenizer, data, task_meta, max_seq_len
    )

    if not examples_meta:
        return 0.0

    # 2. Create fixed-shape batches
    batches, sort_order = create_batches(flat_tokens, max_seq_len, eval_batch_size)

    # 3. Run batched forward
    all_losses, all_predictions = batched_forward(model, batches, device, device_type, amp_dtype)

    # 4. Compute correctness
    correct = compute_task_correctness(
        examples_meta, all_losses, all_predictions,
        flat_tokens, sort_order, eval_batch_size, device
    )

    return correct / len(data)


def evaluate_core(
    model: GPT,
    tokenizer: TiktokenTokenizer,
    device: torch.device,
    max_seq_len: int,
    max_per_task: int = -1,
    cache_dir: Path | None = None,
    device_type: str = "cpu",
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """
    Evaluate a model on the CORE benchmark.

    Args:
        model: The GPT model to evaluate
        tokenizer: The tokenizer
        device: Device to run evaluation on
        max_seq_len: Maximum sequence length (model's block_size)
        max_per_task: Maximum examples per task (-1 for all)
        cache_dir: Directory to cache eval bundle (default: ~/.cache/smolllm)
        device_type: Device type string for autocast.
        amp_dtype: Dtype for autocast.

    Returns:
        Dict with results, centered_results, and core_metric
    """
    model.eval()

    # Setup cache directory
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "smolllm"

    # Download eval bundle
    eval_bundle_dir = download_eval_bundle(cache_dir)

    config_path = eval_bundle_dir / "core.yaml"
    data_base_path = eval_bundle_dir / "eval_data"
    eval_meta_data = eval_bundle_dir / "eval_meta_data.csv"

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    tasks = config['icl_tasks']

    # Load random baseline values
    random_baselines = {}
    with open(eval_meta_data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row['Eval Task']
            random_baseline = row['Random baseline']
            random_baselines[task_name] = float(random_baseline)

    # Evaluate each task
    results = {}
    centered_results = {}

    for task in tasks:
        start_time = time.time()
        label = task['label']
        task_meta = {
            'task_type': task['icl_task_type'],
            'dataset_uri': task['dataset_uri'],
            'num_fewshot': task['num_fewshot'][0],
            'continuation_delimiter': task.get('continuation_delimiter', ' ')
        }

        data_path = data_base_path / task_meta['dataset_uri']
        with open(data_path, 'r', encoding='utf-8') as f:
            data = [json.loads(line.strip()) for line in f]

        # Shuffle for consistent subsampling
        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]

        accuracy = evaluate_task(model, tokenizer, data, device, task_meta, max_seq_len, device_type=device_type, amp_dtype=amp_dtype)
        results[label] = accuracy

        random_baseline = random_baselines[label]
        centered_result = (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)
        centered_results[label] = centered_result

        elapsed = time.time() - start_time
        print(f"  {label}: accuracy={accuracy:.4f}, centered={centered_result:.4f} ({elapsed:.1f}s)")

    core_metric = sum(centered_results.values()) / len(centered_results)

    model.train()

    return {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric
    }

# Dataset Format

## Overview

This project uses the [fineweb-edu-100b-shuffle](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle) dataset from Hugging Face, curated by Andrej Karpathy for language model pretraining.

## Source

- **Repository**: `karpathy/fineweb-edu-100b-shuffle`
- **Original Dataset**: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) by Hugging Face
- **Content**: High-quality educational web content filtered from Common Crawl

## File Format

Data is stored as Apache Parquet files in the `data/` directory.

### Schema

| Column | Type   | Description                          |
|--------|--------|--------------------------------------|
| `text` | string | Raw text content of a web document   |

### File Structure

```
data/
├── shard_00000.parquet
├── shard_00001.parquet
├── shard_00002.parquet
└── ...
```

Each shard contains approximately 50,000+ documents.

### Example Record

```json
{
  "text": "Shipment & Transport-Sea, Air, Rail, Road, Pipeline\nThe mode of transportation is an important consideration when planning the shipment process..."
}
```

## Statistics

Per shard (approximate):
- **Rows**: ~53,000 documents
- **Row groups**: ~52
- **File size**: ~90-95 MB

## Usage

### Download Shards

```bash
# Download 10 shards
uv run python -m smolllm.dataset --num_shards 10
```

### Read Data

```python
import pyarrow.parquet as pq

# Read a shard
table = pq.read_table("data/shard_00000.parquet")

# Iterate over texts
for text in table["text"].to_pylist():
    print(text[:100])
```

### Inspect a Shard

```bash
uv run scripts/inspect_parquet.py data/shard_00000.parquet
```

## Content Examples

The dataset contains diverse educational content:

1. **Technical/Scientific**: Transportation, logistics, engineering
2. **Legal/Government**: Constitutional law, regulations
3. **Literature/Fiction**: Book summaries, literary analysis
4. **History**: Historical events, cultural topics
5. **General Knowledge**: Wikipedia-style educational articles

## License

Refer to the [original dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) for licensing information.

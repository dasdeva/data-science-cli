# ds-cli

Local data science CLI: EDA, outlier detection, regression, and causal inference through a hybrid chat + wizard interface. Computation stays on your machine.

## Privacy

- **Row-level data never leaves your machine.** Claude (Anthropic API) receives only **metadata**: column names, dtypes, summary statistics, and your instructions — not raw rows.

## Requirements

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) for dependencies

## Setup

```bash
cd ds-cli
uv sync
```

Create a `.env` file in the project directory (or export in your shell):

```
ANTHROPIC_API_KEY=your_key_here
```

## Usage

Load a CSV or Parquet file (runs EDA profiling automatically):

```bash
uv run ds load path/to/data.csv
```

Start the interactive session:

```bash
uv run ds chat
```

Special commands in chat: `help`, `history`, `load <path>`, `exit` / `quit`.

## Session logs

Append-only JSONL logs are written under `~/.ds-cli/sessions/` when possible; if the home directory is not writable, logs go to `./.ds-cli/sessions/` in the current working directory (one file per `ds chat` invocation).

## Development

```bash
uv run pytest
```

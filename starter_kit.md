# Starter kit

## Files

You have:

- `data.csv`: 1,460 house sales, one row per house. `SalePrice` is the target; `Id` is a row identifier.
- `data_description.txt`: what every column and category code means.

## Setup

```bash
pip install pandas numpy scikit-learn lightgbm anthropic pydantic
export ANTHROPIC_API_KEY=...   # the key we gave you
```

## Load the data

```python
import numpy as np
import pandas as pd

df = pd.read_csv("path/to/data.csv", keep_default_na=False, na_values=[""])
categorical = df.select_dtypes("object").columns
df[categorical] = df[categorical].astype("category")

y = np.log(df["SalePrice"])
X = df.drop(columns=["Id", "SalePrice"])
```

Notes on the data:
- Empty fields are missing values.
- For most categorical columns, missing means the house doesn't have the item (no pool, no garage, ...). See
  `data_description.txt`.
- `keep_default_na=False` matters: `"None"` is a real `MasVnrType` category, and pandas would otherwise read it as
  missing.

## Get structured output from Claude

```python
import anthropic
from pydantic import BaseModel


class ColumnNote(BaseModel):
    column: str
    meaning: str
    likely_effect_on_price: str


client = anthropic.Anthropic()
response = client.messages.parse(
    model="claude-sonnet-5-5",
    max_tokens=2000,
    system="You are an expert on residential real estate.",
    messages=[{"role": "user", "content": "Explain the column OverallQual in the Ames housing data."}],
    output_format=ColumnNote,
)
note = response.parsed_output   # a ColumnNote instance
print(note, response.usage)
```

## Run generated code with a time limit

One way to execute code an LLM wrote: run it in a separate process, so a hang or crash can't take down your run. Use
it, adapt it, or ignore it if your approach doesn't generate code.

```python
import multiprocessing as mp
import queue


def _run(results, source, entry_point, args):
    try:
        namespace = {}
        exec(source, namespace)
        results.put(("ok", namespace[entry_point](*args)))
    except Exception as e:
        results.put(("error", f"{type(e).__name__}: {e}"))


def run_with_timeout(source, entry_point, *args, timeout=30):
    """Run `entry_point(*args)` from `source` in a child process. Returns (status, value or error)."""
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    results = ctx.Queue()
    proc = ctx.Process(target=_run, args=(results, source, entry_point, args))
    proc.start()
    try:
        outcome = results.get(timeout=timeout)
    except queue.Empty:
        outcome = ("timeout", f"no result after {timeout}s")
    proc.kill()
    proc.join()
    return outcome
```

This is a guard against accidents, not a security sandbox.

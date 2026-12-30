# A sub-agent with a tool that needs pandas

The `data-analyst` sub-agent answers questions about CSV files. Its only tool,
`csv_summary_tool`, imports `pandas`, which Kader does not ship. The tool lists
it in its own `requirements.txt`.

You need [uv](https://docs.astral.sh/uv/) and a working model in
`~/.kader/settings.json`. Run the commands from this directory.

1. See that the package is missing:

   ```bash
   kader doctor
   ```

2. Ask a question. Kader first asks whether it may install `pandas` into
   `.kader/.venv`; answer `y`. Then approve the tool call:

   ```bash
   kader run --yaml analyst.yaml "Which region in sales.csv has the most revenue?"
   ```

   The answer should be North, with 350.

3. Run `kader doctor` again: the package is now installed, and the next run does
   not ask.

If you answer no, the tool is skipped with a warning and Kader still starts.
To start over, delete `.kader/.venv`.

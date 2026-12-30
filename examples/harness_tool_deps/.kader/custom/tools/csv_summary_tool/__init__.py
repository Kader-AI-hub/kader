"""Example custom tool that needs a third-party package (pandas)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from kader.tools.base import BaseTool, ParameterSchema, ToolCategory


class CsvSummaryTool(BaseTool[str]):
    """Describe a local CSV file, or total one column per group."""

    def __init__(self) -> None:
        super().__init__(
            name="csv_summary_tool",
            description=(
                "Summarise a local CSV file. With only a path it returns the "
                "columns and basic statistics. With group_by and value it "
                "returns the total of the value column for each group."
            ),
            parameters=[
                ParameterSchema(
                    name="path",
                    type="string",
                    description="Path of the CSV file",
                ),
                ParameterSchema(
                    name="group_by",
                    type="string",
                    description="Column to group the rows by",
                    required=False,
                ),
                ParameterSchema(
                    name="value",
                    type="string",
                    description="Numeric column to total for each group",
                    required=False,
                ),
            ],
            category=ToolCategory.UTILITY,
        )

    def execute(
        self, path: str, group_by: str | None = None, value: str | None = None
    ) -> str:
        # pandas also accepts URLs; this tool is for local files only.
        file = Path(path)
        if not file.is_file():
            return f"File not found: {path}"
        try:
            data = pd.read_csv(file)
        except (OSError, ValueError) as e:
            return f"Could not read {path}: {e}"

        if not (group_by and value):
            return (
                f"{len(data)} rows, columns: {', '.join(data.columns)}\n\n"
                f"{data.describe().to_string()}"
            )

        for column in (group_by, value):
            if column not in data.columns:
                return f"No column '{column}'. Columns: {', '.join(data.columns)}"
        if not pd.api.types.is_numeric_dtype(data[value]):
            return f"Column '{value}' is not numeric"
        totals = data.groupby(group_by)[value].sum().sort_values(ascending=False)
        return f"Total {value} by {group_by}:\n{totals.to_string(header=False)}"

    async def aexecute(
        self, path: str, group_by: str | None = None, value: str | None = None
    ) -> str:
        return self.execute(path, group_by, value)

    def get_interruption_message(self, path: str = "", **kwargs: Any) -> str:
        return f"execute csv_summary_tool: {path}"

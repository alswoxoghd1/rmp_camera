"""Read the existing setuptools entry points without executing setup.py."""

import ast
from pathlib import Path
import sys

tree = ast.parse(Path(sys.argv[1]).read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
        for keyword in node.keywords:
            if keyword.arg == "entry_points":
                for entry in ast.literal_eval(keyword.value)["console_scripts"]:
                    print(entry.replace(" ", ""))

"""Helpers for safely staging uploaded notebooks."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def load_uploaded_notebook(uploaded_file: Any, loader_factory: Any = None) -> str:
    """Load one uploaded notebook from a unique temporary file and always remove it."""
    if loader_factory is None:
        from langchain_community.document_loaders import NotebookLoader

        loader_factory = NotebookLoader

    temporary_path = None
    try:
        with NamedTemporaryFile(mode="wb", suffix=".ipynb", delete=False) as temporary_file:
            temporary_file.write(uploaded_file.getvalue())
            temporary_path = temporary_file.name

        documents = loader_factory(
            temporary_path,
            include_outputs=True,
            max_output_length=20,
            remove_newline=True,
        ).load()
        if not documents:
            raise ValueError("The uploaded notebook did not contain any readable documents.")
        return documents[0].page_content
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)

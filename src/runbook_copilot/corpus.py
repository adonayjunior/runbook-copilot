from pathlib import Path

from runbook_copilot.models import Document


def load_documents(directory: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        lines = text.splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"Runbook {path.name} must start with a level-one title")
        documents.append(
            Document(
                document_id=path.stem,
                title=lines[0].removeprefix("# ").strip(),
                content="\n".join(lines[1:]).strip(),
            )
        )
    if not documents:
        raise ValueError(f"No Markdown runbooks found in {directory}")
    return documents

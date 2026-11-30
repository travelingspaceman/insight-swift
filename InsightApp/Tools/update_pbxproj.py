#!/usr/bin/env python3
"""
Update InsightApp.xcodeproj for the hybrid-search corpus artifacts.

Why this is a script rather than hand-editing
---------------------------------------------
The project lists every file explicitly in four places (PBXBuildFile,
PBXFileReference, the owning PBXGroup, and a build phase), with stable
identifiers that must agree across all four. There are 4 removals and 11
additions here, so 60 coordinated edits. Doing that by hand is how a project
file ends up with a build file referencing a deleted file reference, which
Xcode reports as an unhelpful "Build input file cannot be found".

It is also idempotent, so it can be re-run after regenerating the corpus.

Critically, this is the build system that actually ships the app. Package.swift
is also updated, but SwiftPM puts resources in `Bundle.module` while all the app
code reads `Bundle.main` -- editing only Package.swift breaks the app at
*runtime*, not compile time.

    python InsightApp/Tools/update_pbxproj.py
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

PROJECT = Path("InsightApp/InsightApp.xcodeproj/project.pbxproj")

#: Files that no longer exist. Every reference to them must go, or the build
#: fails looking for them.
REMOVE = ["EmbeddingVector.swift", "VectorStore.swift", "MiniLM.mlpackage", "embeddings.json"]

#: (filename, group, phase, file-type). `phase` is "Sources" for code and for
#: .mlpackage (Xcode compiles it to .mlmodelc via coremlc), "Resources" for data.
ADD = [
    ("SearchMode.swift", "Models", "Sources", "sourcecode.swift"),
    ("SavedIndex.swift", "Services", "Sources", "sourcecode.swift"),
    ("MappedFile.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("VectorMatrix.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("TopK.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("CorpusDatabase.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("TextNormalizer.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("HybridSearchIndex.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("CorpusMigrator.swift", "Corpus", "Sources", "sourcecode.swift"),
    ("QueryEncoder.mlpackage", "Resources", "Sources", "folder.mlpackage"),
    ("corpus.sqlite3", "Resources", "Resources", "file"),
    ("corpus.paravec", "Resources", "Resources", "file"),
    ("corpus.sentvec", "Resources", "Resources", "file"),
]

#: Deterministic identifiers, so re-running produces no diff. Xcode only needs
#: these to be unique 24-character hex strings.
def identifier(name: str, kind: str) -> str:
    import hashlib

    digest = hashlib.sha1(f"insight-corpus:{kind}:{name}".encode()).hexdigest()
    return digest[:24].upper()


def remove_file(text: str, name: str) -> tuple[str, int]:
    """Strip all four kinds of reference to `name`."""
    removed = 0
    # Lines mentioning the file in a declaration or a list entry. Matching on the
    # /* name */ comment is reliable here because Xcode always writes it.
    pattern = re.compile(
        r"^\t*[0-9A-Fa-f]{24}[0-9A-Za-z]* /\* " + re.escape(name) + r"(?: in (?:Sources|Resources))? \*/.*\n",
        re.MULTILINE,
    )
    text, count = pattern.subn("", text)
    removed += count
    return text, removed


def find_group_children(text: str, group: str) -> int | None:
    """Byte offset just after a group's `children = (` line."""
    match = re.search(
        r"/\* " + re.escape(group) + r" \*/ = \{\n\t*isa = PBXGroup;\n\t*children = \(\n",
        text,
    )
    return match.end() if match else None


def find_phase_files(text: str, phase: str) -> int | None:
    """Byte offset just after a build phase's `files = (` line."""
    match = re.search(
        r"isa = PBX" + phase + r"BuildPhase;\n\t*buildActionMask = [^\n]*\n\t*files = \(\n",
        text,
    )
    return match.end() if match else None


def ensure_corpus_group(text: str) -> str:
    """Create the Services/Corpus group if it does not exist yet."""
    if "/* Corpus */" in text:
        return text

    group_id = identifier("Corpus", "group")
    group = f"""\t\t{group_id} /* Corpus */ = {{
\t\t\tisa = PBXGroup;
\t\t\tchildren = (
\t\t\t);
\t\t\tpath = Corpus;
\t\t\tsourceTree = "<group>";
\t\t}};
"""
    # Insert the group definition before the Services group, then reference it
    # from Services' children.
    anchor = re.search(r"\t\t[0-9A-Fa-f]{24}[0-9A-Za-z]* /\* Services \*/ = \{", text)
    if anchor is None:
        raise SystemExit("could not find the Services group")
    text = text[: anchor.start()] + group + text[anchor.start() :]

    offset = find_group_children(text, "Services")
    if offset is None:
        raise SystemExit("could not find Services children")
    text = text[:offset] + f"\t\t\t\t{group_id} /* Corpus */,\n" + text[offset:]
    return text


def add_file(text: str, name: str, group: str, phase: str, filetype: str) -> str:
    if f"/* {name} */" in text:
        return text  # already present

    file_ref = identifier(name, "fileref")
    build_file = identifier(name, "buildfile")

    # 1. PBXBuildFile
    anchor = text.index("/* Begin PBXBuildFile section */")
    line_end = text.index("\n", anchor) + 1
    entry = (
        f"\t\t{build_file} /* {name} in {phase} */ = {{isa = PBXBuildFile; "
        f"fileRef = {file_ref} /* {name} */; }};\n"
    )
    text = text[:line_end] + entry + text[line_end:]

    # 2. PBXFileReference
    anchor = text.index("/* Begin PBXFileReference section */")
    line_end = text.index("\n", anchor) + 1
    entry = (
        f"\t\t{file_ref} /* {name} */ = {{isa = PBXFileReference; "
        f"lastKnownFileType = {filetype}; path = {name}; sourceTree = \"<group>\"; }};\n"
    )
    text = text[:line_end] + entry + text[line_end:]

    # 3. Owning group
    offset = find_group_children(text, group)
    if offset is None:
        raise SystemExit(f"could not find group {group}")
    text = text[:offset] + f"\t\t\t\t{file_ref} /* {name} */,\n" + text[offset:]

    # 4. Build phase
    offset = find_phase_files(text, phase)
    if offset is None:
        raise SystemExit(f"could not find {phase} build phase")
    text = text[:offset] + f"\t\t\t\t{build_file} /* {name} in {phase} */,\n" + text[offset:]

    return text


def main() -> int:
    if not PROJECT.exists():
        print(f"error: {PROJECT} not found (run from the repository root)")
        return 1

    original = PROJECT.read_text()
    backup = PROJECT.with_suffix(".pbxproj.bak")
    shutil.copy(PROJECT, backup)

    text = original
    for name in REMOVE:
        text, count = remove_file(text, name)
        print(f"  removed {name:26} ({count} reference{'s' if count != 1 else ''})")

    text = ensure_corpus_group(text)

    for name, group, phase, filetype in ADD:
        before = text
        text = add_file(text, name, group, phase, filetype)
        status = "added" if text != before else "already present"
        print(f"  {status:15} {name:26} -> {group}/{phase}")

    PROJECT.write_text(text)

    # Fail loudly rather than leaving a project Xcode cannot open.
    if text.count("/* Begin PBXBuildFile section */") != 1:
        print("error: project structure looks damaged; restoring backup")
        shutil.copy(backup, PROJECT)
        return 1

    print(f"\nwrote {PROJECT} (backup at {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

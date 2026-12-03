# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Rebuild the text inputs used in the full-zip offsets experiment."""

import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

# Pin the source so this branch's Rust comments do not change the experiment.
SOURCE_COMMIT = "d23e0c352a3776ea6ba19d6e0380df679e15e415"
DIGESTS = {
    "guide": "52bb3a8537c9c0d637c3db06a05e4c8bdd274945b1824d9b19b5fa055a3bcbbe",
    "rustdoc": "83c75d38cf339ca8095b24aecc52975ba049eb2beabdec7e04873aba32d395ed",
}


def paragraphs(lines):
    parts = []
    fence = None
    for line in [*lines, ""]:
        line = line.strip()
        if line.startswith(("```", "~~~")):
            if fence is None:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
            line = ""
        if line and fence is None:
            parts.append(line)
        elif parts:
            text = " ".join(parts)
            if text[0].isalpha() and len(text.split()) >= 3:
                yield text
            parts.clear()


def doc_comments(lines):
    comment = []
    for line in [*lines, ""]:
        line = line.strip()
        if line.startswith(("///", "//!")) and not line.startswith("////"):
            comment.append(line[3:].strip())
        elif comment:
            yield from paragraphs(comment)
            comment.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/lance-6027-results/fsst")
    )
    output = parser.parse_args().output
    repo = Path(__file__).resolve().parents[2]
    command = ["git", "-C", str(repo), "archive", SOURCE_COMMIT, "docs/src", "rust"]
    groups = {name: [] for name in DIGESTS}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        with tarfile.open(mode="r|", fileobj=proc.stdout) as tree:
            for member in tree:
                if not member.isfile():
                    continue
                name = member.name
                if name.startswith("docs/src/") and name.endswith(".md"):
                    lines = tree.extractfile(member).read().decode().splitlines()
                    groups["guide"].extend(paragraphs(lines))
                elif (
                    name.startswith("rust/")
                    and name.endswith(".rs")
                    and "/src/pb/" not in name
                ):
                    lines = tree.extractfile(member).read().decode().splitlines()
                    groups["rustdoc"].extend(doc_comments(lines))
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)

    groups["rustdoc"] = list(dict.fromkeys(groups["rustdoc"]))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in groups.items():
        data = ("\n".join(rows) + "\n").encode()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        (output / f"{name}.txt").write_bytes(data)
        print(f"{name}: {len(rows)} rows, SHA-256 {DIGESTS[name]}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Make an access code for one person and store only its scrypt hash.

Author: Sidhaarth Shree

    python app/api/make_code.py <name> --file <access file>          a random 64-character code, shown once
    python app/api/make_code.py <name> --file <access file> --own    type your own code (hidden, at least 32 characters)
    python app/api/make_code.py <name>                                print the line instead of writing it

The access file (CG_ACCESS_FILE) gets one line "name:scrypt$..." per person; an existing line for the same name is
replaced, so running it again rotates that person's code. The file is created readable by its owner only. The code
itself is never written anywhere: note it in a password manager. To revoke a code, delete its line and restart the API.
"""
import argparse
import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.api.auth import DEFAULT_LENGTH, MAX_LENGTH, MIN_LENGTH, hash_code, new_code  # noqa: E402


def make(name: str, code: str = ""):
    code = code or new_code(DEFAULT_LENGTH)
    return code, f"{name}:{hash_code(code)}"


def write_line(path: Path, name: str, line: str) -> None:
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    keep = [x for x in old if not (x.strip() and not x.startswith("#") and x.rsplit(":", 1)[0].strip() == name)]
    fd = os.open(str(path) + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(keep + [line]) + "\n")
    os.chmod(str(path) + ".tmp", 0o600)
    os.replace(str(path) + ".tmp", path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Make an access code for the ContextGuard job API.")
    ap.add_argument("name", help="who the code is for (letters, digits, - and _)")
    ap.add_argument("--file", help="access file to update (CG_ACCESS_FILE)")
    ap.add_argument("--own", action="store_true", help="type your own code instead of a random one")
    a = ap.parse_args()
    if not a.name or not all(c.isalnum() or c in "-_" for c in a.name):
        sys.exit("The name may hold only letters, digits, - and _.")
    code = ""
    if a.own:
        code = getpass.getpass(f"Code for {a.name} (hidden, {MIN_LENGTH} to {MAX_LENGTH} characters): ")
        if not MIN_LENGTH <= len(code) <= MAX_LENGTH or code != code.strip():
            sys.exit(f"Not saved: the code must be {MIN_LENGTH} to {MAX_LENGTH} characters, with no spaces at the ends.")
        if len(set(code)) < 10:
            sys.exit("Not saved: the code repeats too few different characters. Use a longer, more varied one.")
        if getpass.getpass("Type it again: ") != code:
            sys.exit("Not saved: the two codes differ.")
    code, line = make(a.name, code)
    if a.file:
        write_line(Path(a.file), a.name, line)
        print(f"Saved the hash for {a.name} in {a.file}. Restart the job API to use it.")
    else:
        print(f"line for the access file: {line}")
    if not a.own:
        print(f"Code for {a.name} (shown only now, store it in a password manager):\n{code}")


if __name__ == "__main__":
    main()

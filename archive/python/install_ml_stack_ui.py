#!/usr/bin/env python3
"""Disabled archived Textual installer entry point. See MIGRATION.md."""

import sys


def main() -> int:
    """Reject attempts to run the retired installer."""
    print(
        "This archived Python installer is disabled. Use the supported "
        "`rusty-stack` installer instead.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

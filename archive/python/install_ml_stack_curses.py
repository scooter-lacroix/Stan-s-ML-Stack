#!/usr/bin/env python3
"""Disabled archived curses installer entry point. See MIGRATION.md."""

import sys


def cli_main() -> int:
    """Reject attempts to run the retired installer."""
    print(
        "This archived Python installer is disabled. Use the supported "
        "`rusty-stack` installer instead.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(cli_main())

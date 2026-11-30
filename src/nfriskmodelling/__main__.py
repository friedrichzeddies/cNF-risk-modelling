"""Allow ``python -m nfriskmodelling`` to invoke the CLI."""

from nfriskmodelling.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

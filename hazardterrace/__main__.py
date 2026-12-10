"""Execute a named or complete set of public examples."""
import argparse
import sys
from .workflows import run

WEIGHTED_COMMANDS = ("weighted-concordance", "weighted_concordance")


def main():
    if len(sys.argv) > 1 and sys.argv[1] in WEIGHTED_COMMANDS:
        from .weighted_cli import main as weighted_main
        raise SystemExit(weighted_main(sys.argv[2:]))

    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?')
    case = parser.parse_args().case
    found = False
    for name, result in run():
        if case is None or name == case:
            print(name, repr(result))
            found = True
            if case is not None:
                break
    if not found:
        parser.error('unknown workflow')


if __name__ == '__main__':
    main()

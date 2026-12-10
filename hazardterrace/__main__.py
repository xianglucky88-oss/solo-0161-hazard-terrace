"""Execute a named or complete set of public examples."""
import argparse
from .workflows import run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?')
    case = parser.parse_args().case
    if case is not None:
        case = case.strip().lower().replace('-', ' ').replace('_', ' ')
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

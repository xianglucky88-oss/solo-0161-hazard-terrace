"""Execute a named or complete set of public examples."""
import argparse
from .workflows import run

# 新多状态转移工作流的友好调用别名。
WORKFLOW_ALIASES = {
    'transition': 'transition probabilities',
    'transitions': 'transition probabilities',
    'multistate': 'transition probabilities',
    'multi-state': 'transition probabilities',
    'multi_state': 'transition probabilities',
    'transition_probabilities': 'transition probabilities',
    'transition-probabilities': 'transition probabilities',
    'transition probabilities': 'transition probabilities',
}


def _normalize(name):
    return name.strip().lower().replace('_', ' ').replace('-', ' ')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', nargs='?')
    case = parser.parse_args().case
    wanted = None
    if case is not None:
        wanted = WORKFLOW_ALIASES.get(case.strip().lower(), case)
    found = False
    for name, result in run():
        if (wanted is None or name == wanted
                or (case is not None and _normalize(name) == _normalize(case))):
            print(name, repr(result))
            found = True
            if wanted is not None:
                break
    if not found:
        parser.error('unknown workflow')


if __name__ == '__main__':
    main()

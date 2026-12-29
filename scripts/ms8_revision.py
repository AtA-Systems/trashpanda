"""045: bind the historical loader before entering any revision scope."""

from . import ms8_feedback as feedback
from . import ms8_large as loader


def main():
    if loader.messages is not feedback.gen.repair.messages:
        raise RuntimeError("loader already bound to a different message builder")
    feedback.main()


if __name__ == "__main__":
    main()

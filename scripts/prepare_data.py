from sys import argv

from aea.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare", *argv[1:]]))

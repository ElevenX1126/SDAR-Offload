import sys
from pathlib import Path
import benchmark


def main():
    model, manifest, reference, output, idfile, depth = sys.argv[1:7]
    benchmark.ITEM_IDS = tuple(Path(idfile).read_text().split())
    sys.argv = [str(Path(benchmark.__file__).resolve()), model, depth, "1", manifest, reference, output]
    benchmark.main()


if __name__ == "__main__":
    main()

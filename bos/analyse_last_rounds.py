"""Analyze an explicitly selected BOS result CSV without overwriting old data."""
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from repeatedgames.analysis import main
    main()

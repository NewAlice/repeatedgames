"""Explicit single-request connectivity check; may incur provider charges."""
import argparse
from dataclasses import asdict
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', help='Model configuration JSON')
    parser.add_argument('--model', default='opus', help='Configured participant name')
    parser.add_argument('--execute', action='store_true', help='Authorize one model request')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args(argv)
    from repeatedgames.config import load_models
    from repeatedgames.models import create_backend
    try:
        configs = load_models(args.config)
        if args.model not in configs:
            raise ValueError(f'Unknown model {args.model!r}; choose from {list(configs)}')
        config = configs[args.model]
        print(f'Provider: {config.provider}; model: {config.model}')
        if not args.execute:
            print('Preview only. Add --execute to send one request; charges may apply.')
            return
        backend = create_backend(config, allow_download=args.allow_download)
        try:
            result = backend.choose('Choose Option J. Reply with the single letter J.', ('J', 'F'))
            print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        finally:
            backend.close()
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

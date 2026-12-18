"""Every historical entry point must be safe to import and to preview."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
QUERIES = sorted(p for folder in ('all_games', 'bos', 'pd')
                 for p in (ROOT / folder).rglob('*.py')
                 if p.name != 'analyse_last_rounds.py')


class EntrypointTests(unittest.TestCase):
    def test_imports_do_not_load_providers_or_run_experiments(self):
        for path in QUERIES:
            with self.subTest(script=str(path.relative_to(ROOT))):
                program = '''
import runpy, sys
class BlockProviders:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'anthropic', 'openai', 'torch', 'transformers'}:
            raise AssertionError('Provider imported during entry-point import: ' + fullname)
sys.meta_path.insert(0, BlockProviders())
runpy.run_path(sys.argv[1], run_name='import_test')
'''
                result = subprocess.run([sys.executable, '-c', program, str(path)],
                                        cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_help_and_dry_run_from_script_directory(self):
        for path in QUERIES:
            for flag in ('--help', '--dry-run'):
                with self.subTest(script=str(path.relative_to(ROOT)), flag=flag):
                    env = {k: v for k, v in os.environ.items()
                           if not k.endswith('API_KEY') and k not in ('ANTHROPIC_AUTH_TOKEN',)}
                    result = subprocess.run([sys.executable, str(path), flag],
                                            cwd=path.parent, env=env,
                                            capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

import os
from pathlib import Path
import shutil
import subprocess

from loader import fixture
from runtime import OUT, WORK, install, model_paths


install(['bundled'])
source = fixture('phrases')[0]
selection = fixture('translations')[0]
program = WORK / 'f11'
shutil.copyfile(Path(os.environ['KAIRO_INPUT_DRIVER']) / 'f11', program)
program.chmod(0o700)
env = dict(os.environ, HOME=str(WORK), XDG_CACHE_HOME=str(WORK / 'cache'),
           XDG_DATA_HOME=str(WORK / 'data'), XDG_CONFIG_HOME=str(WORK / 'config'))
with (OUT / 'f11.log').open('wb') as log:
    subprocess.run([program, WORK / 'bundled/setsuna-engine', *model_paths(), source, selection],
                   cwd=WORK, env=env, stderr=log, check=True, timeout=150)
print('PASS edit, selection, Esc and cancel with and without lexicon')

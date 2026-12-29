#!/usr/bin/env python3
import json
import os
import subprocess
import sys


with open(os.environ['REPLAY_TRACE'], 'w', buffering=1) as log, subprocess.Popen(
    [os.environ['REPLAY_ENGINE'], *sys.argv[1:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE
) as child:
    sys.stdout.buffer.write(child.stdout.readline())
    sys.stdout.buffer.flush()
    for line in sys.stdin.buffer:
        child.stdin.write(line)
        child.stdin.flush()
        answer = child.stdout.readline()
        log.write(json.dumps([json.loads(line), json.loads(answer)], ensure_ascii=False) + '\n')
        sys.stdout.buffer.write(answer)
        sys.stdout.buffer.flush()
    child.stdin.close()
    if child.wait(timeout=15) != 0:
        raise RuntimeError(child.returncode)

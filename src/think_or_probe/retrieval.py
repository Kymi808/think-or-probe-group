import json
import subprocess
import sys


class Retrieval:
    def __init__(self, root, seed):
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'think_or_probe.ann_worker', str(root), str(seed)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        try:
            if json.loads(self.process.stdout.readline()) != {'ready': True}:
                raise RuntimeError('Retrieval failed to initialize')
        except BaseException:
            self.close()
            raise

    def request(self, kind, query, **fields):
        self.process.stdin.write(json.dumps({'kind': kind, 'query': query.tolist(), **fields}) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Retrieval worker exited')
        return json.loads(line)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.communicate('{"close": true}\n', timeout=15)
            except (subprocess.TimeoutExpired, BrokenPipeError):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

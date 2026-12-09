"""A llama-server of our own (127.0.0.1 only), started and stopped by its owner; requests by urllib.
Every reply: greedy (temperature 0), the prompt as rendered text (her own template, already applied), the adapters'
scales given PER REQUEST (adapters not listed are at 0)."""
import json
import os
import subprocess
import time
import urllib.request

SERVER = os.environ.get('LLAMA_SERVER', 'llama-server')   # release: the lab used Homebrew's llama.cpp build cd644c395


class Server:
    def __init__(self, model, loras=(), ctx=8192, port=None, log=None, extra=()):
        if port is None:                       # pick any free loopback port
            import socket
            with socket.socket() as so:
                so.bind(('127.0.0.1', 0))
                port = so.getsockname()[1]
        self.port, self.loras = port, list(loras)
        cmd = [SERVER, '-m', model, '-c', str(ctx), '--port', str(port), '--host', '127.0.0.1', '-ngl', '99', '-np', '1',
               '--no-webui'] + list(extra)
        if self.loras:
            cmd += ['--lora', ','.join(self.loras), '--lora-init-without-apply']
        self.log = open(log or os.devnull, 'a')
        t0 = time.time()
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f'llama-server exited {self.p.returncode}; see {log}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                    if json.loads(r.read()).get('status') == 'ok':
                        break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t0 > 120:
                self.stop()
                raise RuntimeError('llama-server did not come up in 120 s')
            time.sleep(0.25)
        self.start_sec = round(time.time() - t0, 2)

    def post(self, path, obj, timeout=600):
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data=json.dumps(obj).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def get(self, path):
        with urllib.request.urlopen(f'http://127.0.0.1:{self.port}{path}', timeout=10) as r:
            return json.loads(r.read())

    def complete(self, prompt, n_predict, lora_on=None, ignore_eos=False):
        """lora_on: index of the adapter awake (scale 1), or None = plain (every adapter at 0)."""
        body = dict(prompt=prompt, n_predict=n_predict, temperature=0.0, top_k=1, cache_prompt=True,
                    ignore_eos=ignore_eos, lora=[dict(id=i, scale=1.0 if i == lora_on else 0.0) for i in range(len(self.loras))])
        t0 = time.time()
        r = self.post('/completion', body)
        r['wall_sec'] = round(time.time() - t0, 3)
        return r

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.log.close()

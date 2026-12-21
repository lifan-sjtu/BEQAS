import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from experiments.problem_agent import analyze, FIELDS


def test_local_model():
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path,self.headers["Authorization"],req["model"]))
            answer = dict.fromkeys(FIELDS)
            answer.update(target="ghz",n=2)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=json.dumps(answer)))])).encode())

    with HTTPServer(("127.0.0.1",0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            data = analyze("Bell","custom",f"http://127.0.0.1:{server.server_port}/v1/","fake-token","test-model")
            assert data["target"]=="ghz"
            assert seen==[("/v1/chat/completions","Bearer fake-token","test-model")]
        finally:
            server.shutdown()


def test_reject_plain_http():
    with pytest.raises(ValueError):
        analyze("Bell","custom","http://example.org/v1","fake-token","test-model")

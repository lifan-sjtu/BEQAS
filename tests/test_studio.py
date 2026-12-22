import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


class QuietHandler:
    def log_message(self, *args):
        pass


def test_workbench_assets_and_validation():
    from experiments import studio

    handler = type("QuietStudioHandler", (QuietHandler, studio.Handler), {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        with urllib.request.urlopen(base + path) as response:
            return response.status, response.headers.get_content_type(), response.read().decode()

    def post(path, body, *, origin=None, content_type="application/json"):
        headers = {"Content-Type": content_type}
        if origin is not None:
            headers["Origin"] = origin
        request = urllib.request.Request(
            base + path, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    task = {
        "version": 2,
        "n_qubits": 2,
        "objective": {
            "type": "hamiltonian",
            "terms": [[1, "ZI"], [-1, "IX"]],
            "direction": "min",
            "offset": 0,
        },
    }
    try:
        status, content_type, html = get("/")
        assert status == 200 and content_type == "text/html"
        assert "量子线路工作台" in html
        assert 'id="stepsNav"' in html and "/assets/app.js" in html
        assert 'id="problem"' in html and 'id="confirmModel"' in html

        _, content_type, css = get("/assets/styles.css")
        assert content_type == "text/css" and "--ink" in css
        _, content_type, script = get("/assets/app.js")
        assert content_type == "text/javascript" and "async function refresh" in script
        _, _, history = get("/api/history")
        rows = json.loads(history)
        assert isinstance(rows, list) and rows
        assert any(row["id"].startswith("demo-") for row in rows)
        assert all({"title", "kind", "demo", "budget"} <= set(row) for row in rows)

        status, message = post("/validate", {"task": task}, origin=base)
        assert status == 200 and json.loads(message) == "模型校验通过"
        status, _ = post("/validate", {"task": task})
        assert status == 403
        status, _ = post("/validate", {"task": task}, origin="http://example.com")
        assert status == 403
        status, _ = post("/validate", {"task": task}, origin=base,
                         content_type="text/plain")
        assert status == 403
        status, message = post("/validate", {"task": dict(task, n_qubits=1)}, origin=base)
        assert status == 400 and message

        with pytest.raises(urllib.error.HTTPError) as error:
            get("/missing")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

import io
import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import http.client
from inference.company_api import CompanySelectorAPI
from run_company_windows import CATEGORIES, SMOKE_CATEGORY, main


class CompanyWindowsTests(unittest.TestCase):
    def test_full_and_smoke_use_existing_tree(self):
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, self.headers["Authorization"], self.headers["Accept"], body))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                for chunk in ('{"log":["syslog_brief"],', '"kpi":{}}'):
                    event = {"choices":[{"index":0,"delta":{"content":chunk}}]}
                    self.wfile.write(("data: " + json.dumps(event) + "\r\n\r\n").encode())
                self.wfile.write(b"data: [DONE]\r\n\r\n")

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                root = Path(temp)
                zpath = root/"data.zip"
                with zipfile.ZipFile(zpath, "w") as z:
                    for cat in CATEGORIES:
                        for i in range(200):
                            truth = "synthetic_a" if i % 2 else "synthetic_b"
                            label = {
                                "alarm_time": 1760640900000, "sop": "synthetic sop",
                                "root_cause": {"category":truth},
                                "root_cause_candidates":[{"category":"synthetic_a"},{"category":"synthetic_b"}],
                                "semantic_labels": {"root_cause":{"category":truth},
                                    "anomaly_logs":{"syslog_brief":{f"event_{i % 2}":1}}},
                            }
                            z.writestr(f"DatasetNew/{cat}/{cat}_{i}_label_{9000+i}.json", json.dumps(label))
                cfg = root/"opencode.jsonc"
                cfg.write_text('''{
                    // fixture: only the mock socket is used
                    "provider":{"myllm":{"npm":"@ai-sdk/openai-compatible",
                        "options":{"baseURL":"http://100.64.1.1:80/v1",
                                   "headers":{"authorization":"Bearer {env:TEST_COMPANY_KEY}"},},},},
                }''', encoding="utf-8-sig")
                orig = http.client.HTTPConnection
                def local_conn(host, port, timeout):
                    self.assertEqual((host, port), ("100.64.1.1", 80))
                    return orig("127.0.0.1", httpd.server_port, timeout=timeout)
                with patch.object(http.client, "HTTPConnection", side_effect=local_conn), patch.dict(os.environ, {"TEST_COMPANY_KEY":"dummy"}):
                    with self.assertRaisesRegex(RuntimeError, "HTTP blocked"):
                        CompanySelectorAPI(cfg)
                    for run, opts, n, calls in (("smoke", ["--smoke"], 1, 2), ("full", [], 600, 24)):
                        seen.clear()
                        out = root/run
                        tail = ["--allow-private-http", "--opencode-config", str(cfg),
                                "--dataset-zip", str(zpath), "--output", str(out)]
                        with patch.object(sys, "argv", ["launcher", *opts, *tail]), redirect_stdout(io.StringIO()) as log:
                            self.assertEqual(main(), 0, log.getvalue())
                        assert len(seen)==calls
                        for path, auth, accept, body in seen:
                            self.assertEqual((path,auth,accept), ("/v1/chat/completions","Bearer dummy","text/event-stream"))
                            self.assertEqual(body["model"],"maas-glm-5.1-zhipu")
                            self.assertEqual(body["response_format"],{"type":"json_object"})
                            self.assertEqual(body["thinking"],{"type":"disabled"})
                            self.assertTrue(body["stream"])
                            self.assertNotIn("root_cause\"", body["messages"][0]["content"])
                        result = json.loads((out/"tree/evaluation.json").read_text("utf-8"))
                        self.assertEqual(result["selector_backend"], "company-api")
                        self.assertEqual(result["metrics"][-1]["evaluated_count"], n)
                        self.assertEqual(set(result["splits"]), {SMOKE_CATEGORY} if run == "smoke" else set(CATEGORIES))
                        for split in result["splits"].values():
                            self.assertEqual(split["train_indices"],list(range(50)))
                            self.assertEqual(split["test_indices"],list(range(50, 51 if run == "smoke" else 200)))
            finally:
                httpd.shutdown()
                t.join(timeout=5)

    def test_incomplete_sse_fails(self):
        with self.assertRaisesRegex(ValueError,"incomplete"):
            CompanySelectorAPI._read_stream(io.BytesIO(b'data: {"choices":[]}\n\n'))


if __name__ == "__main__":
    unittest.main()


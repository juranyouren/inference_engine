"""Opt-in Windows/company OpenAI-compatible backend for the SIG27 Selector."""
import http.client
import ipaddress
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

_SHARED_AND_PRIVATE = tuple(map(ipaddress.ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7",
)))
_STRING = r'"(?:\\.|[^"\\])*"'
DEFAULT_CONFIG = Path.home() / ".config" / "opencode" / "opencode.jsonc"


def _load(path):
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub(_STRING + r"|//[^\r\n]*|/\*[\s\S]*?\*/",
                  lambda m: m[0] if m[0][0] == '"' else " ", text)
    text = re.sub(_STRING + r"|,(?=\s*[\]}])",
                  lambda m: m[0] if m[0][0] == '"' else "", text)
    return json.loads(text)


def _resolve(value):
    if not isinstance(value, str):
        raise ValueError("not text")
    value = re.sub(r"\{env:([A-Za-z_][A-Za-z_0-9]*)\}",
                   lambda m: os.environ[m[1]], value).strip()
    if not value or "{env:" in value:
        raise ValueError("invalid setting")
    return value


class CompanySelectorAPI:
    def __init__(self, config_path=DEFAULT_CONFIG, provider="myllm",
                 model="maas-glm-5.1-zhipu", *, allow_private_http=False):
        self.model = model
        try:
            cfg = _load(Path(config_path))["provider"][provider]
            if cfg.get("npm") != "@ai-sdk/openai-compatible":
                raise ValueError("wrong provider type")
            opts = cfg["options"]
            headers = opts.get("headers") or {}
            auth = next((v for k, v in headers.items() if k.lower() == "authorization"), None)
            self._auth = _resolve(auth) if auth is not None else "Bearer " + _resolve(opts["apiKey"])
            if not re.fullmatch(r"Bearer [\x21-\x7e]+", self._auth, re.I):
                raise ValueError("invalid bearer token")
            url = urlsplit(_resolve(opts["baseURL"]))
            self._port = url.port
            if not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError("invalid base URL")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError("Company API config invalid: check provider, baseURL and local credentials.") from None
        if url.scheme == "http":
            try:
                ip = ipaddress.ip_address(url.hostname)
                ip = getattr(ip, "ipv4_mapped", None) or ip
            except ValueError:
                ip = None
            if not allow_private_http or ip is None or not any(ip in net for net in _SHARED_AND_PRIVATE):
                raise RuntimeError("Company API HTTP blocked. Use HTTPS or explicitly allow an approved private IP.")
        elif url.scheme != "https":
            raise RuntimeError("Company API requires HTTP or HTTPS.")
        self._host = url.hostname
        self._https = url.scheme == "https"
        self._path = url.path.rstrip("/")
        if not self._path.endswith("/chat/completions"):
            self._path += "/chat/completions"

    def _one(self, prompt, max_tokens):
        request = {
            "model": self.model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"}, "max_tokens": max_tokens,
            "temperature": 0.8, "top_p": 0.9,
        }
        cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        conn = cls(self._host, port=self._port, timeout=120)
        try:
            # Direct connection: no environment proxy, redirects, or credential forwarding.
            conn.request("POST", self._path, json.dumps(request, ensure_ascii=False).encode("utf-8"), {
                "Authorization": self._auth, "Content-Type": "application/json",
                "Accept": "text/event-stream",
            })
            with conn.getresponse() as res:
                if not 200 <= res.status < 300:
                    raise RuntimeError(f"Company API HTTP status {res.status}; response body withheld.")
                if res.getheader("Content-Type", "").split(";")[0].lower().strip() != "text/event-stream":
                    raise RuntimeError("Company API did not return text/event-stream.")
                result = self._read_stream(res)
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError("Company API transport/SSE error: " + type(exc).__name__) from None
        finally:
            conn.close()
        return result

    @staticmethod
    def _read_stream(res):
        parts, event, size, done = [], [], 0, False
        while not done:
            raw = res.readline(1_048_577)
            if not raw:
                break
            size += len(raw)
            if len(raw) > 1_048_576 or size > 8_388_608:
                raise ValueError("SSE limit")
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                event.append(line[5:].removeprefix(" "))
            elif not line and event:
                data = "\n".join(event)
                event.clear()
                if data.strip() == "[DONE]":
                    done = True
                    continue
                obj = json.loads(data)
                if not isinstance(obj, dict) or "error" in obj:
                    raise ValueError("invalid SSE event")
                for choice in obj.get("choices") or []:
                    if choice.get("index", 0) == 0:
                        item = (choice.get("delta") or {}).get("content")
                        if isinstance(item, str):
                            parts.append(item)
        if not done or not parts:
            raise ValueError("SSE incomplete")
        return "".join(parts)

    def selector_samples(self, prompt, max_tokens):
        # Two independent one-completion requests preserve two samples even on providers without n=2.
        samples = []
        for _ in range(2):
            content = self._one(prompt, max_tokens)
            try:
                obj = json.loads(content)
            except ValueError:
                raise RuntimeError("Company API Selector returned invalid JSON; no fallback was used.") from None
            if (not isinstance(obj, dict) or not isinstance(obj.get("log"), list)
                    or not isinstance(obj.get("kpi"), dict)
                    or any(not isinstance(x, str) for x in obj["log"])
                    or any(not isinstance(k, str) or not isinstance(v, list)
                           or any(not isinstance(x, str) for x in v)
                           for k, v in obj["kpi"].items())
                    or not (obj["log"] or obj["kpi"])):
                raise RuntimeError("Company API Selector returned invalid log/kpi structure.")
            samples.append(content)
        return samples


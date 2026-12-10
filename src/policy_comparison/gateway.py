"""Small serial client for the PipeChina chat gateway."""

import json
import subprocess
import time
from pathlib import Path

MODELS = {
    "glm-pro": ("glm-51-pd", "PIPELINE_GLM_PRO_API_KEY"),
    "deepseek": ("deepseekv4-flash", "PIPELINE_DEEPSEEK_API_KEY"),
}


class GatewayError(RuntimeError):
    pass


class Gateway:
    def __init__(self, env_file: Path, model: str):
        route, key = MODELS[model]
        self.url = f"https://maas.pipechina.com.cn/openapi/v1/{route}/chat/completions"
        self.model = model
        settings = dict(
            line.split("=", 1)
            for line in env_file.read_text().splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        )
        self.key = settings.get(key, "").strip().strip("'\"")
        if not self.key:
            raise GatewayError(f"missing {key}")

    def chat(self, messages, max_tokens=2500):
        body = json.dumps(
            {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0},
            ensure_ascii=False,
        )
        # Pass the token and request body through stdin rather than process arguments.
        config = "\n".join(
            f"{name} = {json.dumps(value, ensure_ascii=False)}"
            for name, value in (
                ("url", self.url),
                ("header", f"Authorization: Bearer {self.key}"),
                ("header", "Content-Type: application/json"),
                ("data-binary", body),
            )
        )
        start = time.monotonic()
        result = subprocess.run(
            ["curl", "-q", "--silent", "--show-error", "--connect-timeout", "15",
             "--max-time", "115", "--write-out", "\n%{http_code}", "--config", "-"],
            input=config, text=True, capture_output=True,
        )
        if result.returncode:
            raise GatewayError(f"curl exit {result.returncode}")
        response, _, status = result.stdout.rpartition("\n")
        if status != "200":
            raise GatewayError(f"HTTP {status}")
        try:
            payload = json.loads(response)
            choice = payload["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise GatewayError(f"empty completion ({choice.get('finish_reason')})")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise GatewayError("invalid chat response") from exc
        return content, {
            "seconds": round(time.monotonic() - start, 2),
            "tokens": payload.get("usage", {}).get("total_tokens"),
        }

import json
import subprocess

import pytest

from policy_comparison.gateway import Gateway, GatewayError


def test_curl_uses_tls_and_keeps_payload_off_argv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PIPELINE_GLM_PRO_API_KEY=fixture-key\n")

    def call(argv, *, input, text, capture_output):
        assert "fixture-key" not in " ".join(argv)
        assert "--insecure" not in argv
        assert "Authorization: Bearer fixture-key" in input
        assert "测试数据" in input
        response = {"choices": [{"message": {"content": "OK"}}], "usage": {"total_tokens": 9}}
        return subprocess.CompletedProcess(argv, 0, stdout=f"{json.dumps(response)}\n200")

    monkeypatch.setattr(subprocess, "run", call)
    answer, stats = Gateway(env_file, "glm-pro").chat([{"role": "user", "content": "测试数据"}])
    assert answer == "OK"
    assert stats["tokens"] == 9


def test_gateway_http_error_does_not_print_response(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("PIPELINE_DEEPSEEK_API_KEY=fixture-key\n")

    def call(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout="private response\n406")

    monkeypatch.setattr(subprocess, "run", call)
    with pytest.raises(GatewayError, match="^HTTP 406$"):
        Gateway(env_file, "deepseek").chat([])

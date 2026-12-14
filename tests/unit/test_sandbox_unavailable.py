"""Without proper isolation nothing runs. These tests need no Docker."""

import asyncio
import json
from typing import Any

import pytest

from faultline.sandbox.docker import DockerSandbox, SandboxUnavailable

GOOD = {
    "ServerVersion": "1",
    "OSType": "linux",
    "MemoryLimit": True,
    "SwapLimit": True,
    "CpuCfsQuota": True,
    "PidsLimit": True,
}


def test_missing_cli() -> None:
    with pytest.raises(SandboxUnavailable, match="cannot run"):
        asyncio.run(DockerSandbox(docker="no-such-docker-binary").run(["true"]))


@pytest.mark.parametrize(
    ("info", "image_code", "message"),
    [
        ({}, 0, "not reachable"),
        (GOOD | {"OSType": "windows"}, 0, "Linux containers"),
        (GOOD | {"SwapLimit": False}, 0, "SwapLimit"),
        (GOOD, 1, "not found"),
    ],
)
def test_refuses_and_creates_nothing(info: dict[str, Any], image_code: int, message: str) -> None:
    calls: list[str] = []

    class Fake(DockerSandbox):
        async def _cli(self, *arguments: str) -> tuple[int, str, str]:
            calls.append(arguments[0])
            if arguments[0] == "info":
                return 0, json.dumps(info), ""
            return image_code, "sha256:x", ""

    with pytest.raises(SandboxUnavailable, match=message):
        asyncio.run(Fake().run(["true"]))
    assert set(calls) <= {"info", "image"}

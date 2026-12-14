import asyncio
import os
import subprocess

import pytest

from faultline.sandbox.docker import LABEL, DockerSandbox, SandboxUnavailable


def leftover_containers() -> list[str]:
    done = subprocess.run(
        ["docker", "ps", "--all", "--quiet", f"--filter=label={LABEL}=1"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return done.stdout.split()


@pytest.fixture(autouse=True)
def docker_required() -> None:
    try:
        asyncio.run(DockerSandbox().check())
    except SandboxUnavailable as error:
        if os.environ.get("FAULTLINE_REQUIRE_DOCKER") == "1":
            pytest.fail(f"Docker is required here: {error}")
        pytest.skip(f"Docker sandbox unavailable: {error}")

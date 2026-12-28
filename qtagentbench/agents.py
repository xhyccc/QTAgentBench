"""Isolated SDK sessions for the order and controller challenges."""

import shutil
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from tempfile import TemporaryDirectory

from . import MODEL_NAMES

SYSTEM = (
    "You are a quantitative trading operations agent in a synthetic simulator. "
    "Do not use external tools, files, code execution or the network. "
    "Return only a JSON object, without markdown or commentary."
)


def now():
    return datetime.now(timezone.utc).isoformat()


def describe_models(models, effort):
    names = ", ".join(f"{MODEL_NAMES[m]} ({m})" for m in models)
    return f"{names}; reasoning_effort={effort}"


def unique(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


@asynccontextmanager
async def runtime():
    """Use only the CLI's existing sign-in. The empty working directory has no benchmark files."""
    with TemporaryDirectory(prefix="qt-observation-") as name:
        try:
            from copilot import CopilotClient, RuntimeConnection
        except ModuleNotFoundError as exc:
            if exc.name != "copilot":
                raise
            raise RuntimeError("Live inference requires qtagentbench/requirements-live.txt") from exc
        path = shutil.which("copilot")
        if not path:
            raise RuntimeError("Install and sign in to GitHub Copilot CLI first")
        connection = RuntimeConnection.for_spawned_stdio(path=path, working_directory=name)
        async with CopilotClient(
            mode="coding-agent", github={"use_logged_in_user": True}, runtime=connection
        ) as client:
            if not (await client.get_auth_status()).is_authenticated:
                raise RuntimeError("No signed-in Copilot user")
            yield client, name


async def sdk_session(client, directory, *, model, effort, system=SYSTEM):
    from copilot import PermissionNoResult

    return await client.create_session(
        model=model,
        working_directory=directory,
        system_message={"mode": "replace", "content": system},
        tools={"available_tools": []},
        permissions={"on_request": lambda *_: PermissionNoResult()},
        skills={"enabled": False},
        enable_config_discovery=False,
        mcp={"enable_apps": False},
        state={"enable_cross_session_store": False, "skip_embedding_retrieval": True},
        inference={"reasoning_effort": effort},
    )


async def ask_sdk(session, prompt, *, model):
    usage = []

    def observe(event):
        if event.type.value == "assistant.usage":
            usage.append(event.data)

    unsubscribe = session.on(observe)
    try:
        result = await session.send_and_wait(prompt, timeout=120, max_tool_turns=1)
    finally:
        unsubscribe()
    if not result or not usage or any(u.model != model for u in usage):
        raise RuntimeError("Missing SDK answer or unexpected model identity")
    return result.data.content, {
        "input": sum(u.input_tokens for u in usage),
        "output": sum(u.output_tokens for u in usage),
    }

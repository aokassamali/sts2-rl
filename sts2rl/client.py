"""Start one headless game process and exchange JSON commands with it."""
from contextlib import contextmanager
import json
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading


CLI = Path(__file__).resolve().parents[1] / "third_party" / "sts2-cli"
ENGINE = CLI / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"


def collect_replies(stdout, replies):
    # A separate reader lets us time out if the engine stops responding.
    try:
        for line in stdout:
            if line.lstrip().startswith("{"):
                replies.put(line)
    finally:
        replies.put(None)


def read_reply(replies):
    try:
        line = replies.get(timeout=60)
    except queue.Empty:
        raise TimeoutError("No engine response within 60 seconds.") from None
    if line is None:
        raise RuntimeError("Engine closed its output unexpectedly.")
    reply = json.loads(line)
    if reply.get("type") == "error":
        raise RuntimeError(f"Engine error: {reply}")
    return reply


@contextmanager
def open_engine(engine_path=ENGINE):
    """Yield a send(command) function, then shut down the engine on exit."""
    engine_path = Path(engine_path).resolve()
    if not engine_path.is_file():
        raise FileNotFoundError(f"Missing {engine_path}. Run the CLI setup/build first.")
    dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")

    # Keep noisy .NET logs off the terminal, but show the last lines on failure.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        [dotnet, str(engine_path)], cwd=CLI, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
    ) as engine:
        replies = queue.Queue()
        reader = threading.Thread(target=collect_replies, args=(engine.stdout, replies))
        reader.start()

        def send(command):
            engine.stdin.write(json.dumps(command) + "\n")
            engine.stdin.flush()
            return read_reply(replies)

        try:
            if read_reply(replies).get("type") != "ready":
                raise RuntimeError("Expected the engine's ready message.")
            yield send
        except Exception as exc:
            errors.seek(0)
            tail = errors.read().decode(errors="replace").splitlines()[-5:]
            if tail:
                raise RuntimeError(f"{exc}\n" + "\n".join(tail)) from exc
            raise
        finally:
            # EOF requests a clean exit, including after Ctrl+C or a failed fight.
            try:
                engine.stdin.close()
            except BrokenPipeError:
                pass
            try:
                engine.wait(timeout=3)
            except subprocess.TimeoutExpired:
                engine.kill()
                engine.wait()
            reader.join()

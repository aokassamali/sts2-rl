"""Run from the project root: python3 watch_fight.py"""
import json
from pathlib import Path
import shutil
import subprocess
import time

from sts2rl.agents.random_agent import random_move


ROOT = Path(__file__).resolve().parent
CLI = ROOT / "third_party" / "sts2-cli"
ENGINE = CLI / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"


def read_reply(engine):
    for line in engine.stdout:
        if line.lstrip().startswith("{"):
            reply = json.loads(line)
            if reply.get("type") == "error":
                raise RuntimeError(f"Engine error: {reply}")
            return reply
    raise RuntimeError("Engine closed its output. Check the .NET messages above.")


def send(engine, command):
    # The CLI reads one JSON command per line and replies with one JSON object.
    engine.stdin.write(json.dumps(command) + "\n")
    engine.stdin.flush()
    return read_reply(engine)


def name(item):
    value = item["name"]
    return value.get("en", "?") if isinstance(value, dict) else value


def watch(engine):
    if read_reply(engine).get("type") != "ready":
        raise RuntimeError("Expected the engine's ready message.")
    send(engine, {"cmd": "start_run", "character": "Ironclad", "ascension": 0,
                  "seed": "FIRSTTURN", "lang": "en"})
    state = send(engine, {"cmd": "enter_room", "type": "combat"})
    if state.get("decision") != "combat_play":
        raise RuntimeError(f"Expected to enter combat, got: {state}")

    while state.get("decision") == "combat_play":
        print(f"\nTurn {state['round']} | HP {state['player']['hp']} | Energy {state['energy']}")
        print("Hand:", ", ".join(f"[{c['index']}] {name(c)}" for c in state["hand"]))
        print("Enemies:", ", ".join(
            f"[{e['index']}] {name(e)} ({e['hp']} HP)" for e in state["enemies"]
        ))

        move = random_move(state)
        print("Agent chose:", json.dumps(move), flush=True)
        time.sleep(1)
        state = send(engine, move)

    print(f"Next decision: {state.get('decision')}; HP: {state.get('player', {}).get('hp', '?')}")
    if state.get("decision") in ("card_reward", "map_select"):
        print("Fight complete.")
    elif state.get("decision") == "game_over":
        print("Run over.")
    else:
        print("Stopped at a decision outside the combat policy.")


def main():
    if not ENGINE.is_file():
        raise SystemExit(f"Missing {ENGINE}. Run the CLI setup/build first.")
    dotnet = shutil.which("dotnet") or str(Path.home() / ".dotnet/dotnet")
    with subprocess.Popen([dotnet, str(ENGINE)], cwd=CLI, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as engine:
        try:
            watch(engine)
        finally:
            # Closing stdin tells an idle CLI to exit; also clean up on Ctrl+C.
            engine.stdin.close()
            try:
                engine.wait(timeout=3)
            except subprocess.TimeoutExpired:
                engine.kill()


if __name__ == "__main__":
    main()

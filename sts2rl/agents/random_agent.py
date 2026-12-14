import random

def legal_combat_moves(state):
    """Return the available commands for this combat decision."""
    moves = [{"cmd": "action", "action": "end_turn"}]

    for card in state["hand"]:
        if not card["can_play"]:
            continue

        if card["target_type"] == "AnyEnemy":
            for enemy in state["enemies"]:
                moves.append({
                    "cmd": "action",
                    "action": "play_card",
                    "args": {
                        "card_index": card["index"],
                        "target_index": enemy["index"],
                    },
                })
        else:
            # The solo CLI resolves every other card target itself.
            moves.append({
                "cmd": "action",
                "action": "play_card",
                "args": {"card_index": card["index"]},
            })

    return moves


def random_move(state):
    """Choose a random move from state"""
    moves = legal_combat_moves(state)
    return random.choice(moves)


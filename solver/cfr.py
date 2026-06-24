from abstraction.abstraction import Abstraction
from game.game_tree import GameState


def get_info_set_key(state: GameState, player: int, abstraction: Abstraction) -> str:
    """The information-set key for `player` at `state`: their abstracted
    bucket plus the public betting history."""
    bucket = abstraction.bucket_for(state, player)
    return f"{bucket}|{state.history}"

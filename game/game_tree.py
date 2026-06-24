from game.betting import BettingState
from game.evaluator import evaluate

_STREET_BOARD_SIZE = {0: 0, 1: 3, 2: 4, 3: 5}
_ACTION_CHARS = {"fold": "f", "call": "c", "raise": "r"}


def first_to_act(street: int) -> int:
    """Which player acts first on `street`: the button (0) preflop, the big
    blind (1) on every street after -- the standard heads-up quirk."""
    return 0 if street == 0 else 1


class GameState:
    def __init__(
        self,
        betting: BettingState,
        board: list[int],
        hole_cards: list[list[int]],
        history: str,
    ):
        """A single node in the game tree: current betting state, community
        cards revealed so far, both players' hole cards, and the action
        history string so far (see the "Game Engine" section of README.md
        for the exact history format)."""
        self.betting = betting
        self.board = board
        self.hole_cards = hole_cards
        self.history = history

    @property
    def to_act(self) -> int:
        """Index (0 or 1) of the player whose decision this is."""
        return self.betting.to_act

    def legal_actions(self) -> list[str]:
        """Legal actions for the player to act; see BettingState.legal_actions."""
        return self.betting.legal_actions()

    def is_chance_node(self) -> bool:
        """True when the current street's board cards have not yet been dealt."""
        if self.betting.folded:
            return False
        return len(self.board) < _STREET_BOARD_SIZE[self.betting.street]

    def cards_needed_for_chance(self) -> int:
        """How many community cards remain to be dealt for the current
        street (valid when `is_chance_node()` is True)."""
        return _STREET_BOARD_SIZE[self.betting.street] - len(self.board)

    def is_terminal(self) -> bool:
        """True if a fold occurred, or river betting has closed."""
        if self.betting.folded:
            return True
        return (
            self.betting.street == 3
            and self.betting.is_betting_closed()
            and not self.is_chance_node()
        )

    def apply_action(self, action: str) -> "GameState":
        """Apply a betting action ("fold"/"call"/"raise").

        When this action closes betting on the current street, advances to
        the next street (resetting raises_this_street) and appends '/' to
        history. Does not deal board cards for the new street; see
        `is_chance_node` / `deal_cards`.
        """
        new_betting = self.betting.apply(action)
        history_suffix = _ACTION_CHARS[action]
        if (
            not new_betting.folded
            and new_betting.is_betting_closed()
            and new_betting.street < 3
        ):
            next_street = new_betting.street + 1
            new_betting = new_betting.next_street(next_street, first_to_act(next_street))
            history_suffix += "/"
        return GameState(
            new_betting, list(self.board), self.hole_cards, self.history + history_suffix
        )

    def deal_cards(self, cards: list[int]) -> "GameState":
        """Reveal community cards for a chance node (flop: 3, turn/river: 1)."""
        return GameState(
            self.betting, self.board + list(cards), self.hole_cards, self.history
        )

    def utility(self, player: int, showdown_cache: dict | None = None) -> int:
        """Net chips won (positive) or lost (negative) by `player` at this
        terminal state. utility(0) + utility(1) always equals zero.

        If the opponent folded, `player`'s net result is the chips they win
        (or lose) relative to their own contribution. Otherwise, resolves by
        showdown via game.evaluator.evaluate; a tied pot is split evenly,
        with any odd remaining chip awarded to player 0.

        `showdown_cache`, if given, memoizes each player's hand evaluation by
        (hole, board) -- across one CFR training iteration, hole cards and
        the final board are fixed, so many terminal histories share the same
        showdown and would otherwise re-evaluate it redundantly.
        """
        contributions = self.betting.contributions
        if self.betting.folded:
            folder = self.betting.to_act
            if player == folder:
                return -contributions[player]
            return contributions[folder]

        pot = self.betting.pot
        hand0 = self._evaluate_hand(0, showdown_cache)
        hand1 = self._evaluate_hand(1, showdown_cache)
        if hand0 == hand1:
            half = pot // 2
            winnings = [half + (pot % 2), half]
        elif hand0 > hand1:
            winnings = [pot, 0]
        else:
            winnings = [0, pot]
        net = [winnings[0] - contributions[0], winnings[1] - contributions[1]]
        return net[player]

    def _evaluate_hand(self, player: int, showdown_cache: dict | None) -> tuple:
        if showdown_cache is None:
            return evaluate(self.hole_cards[player] + self.board)
        key = (tuple(sorted(self.hole_cards[player])), tuple(sorted(self.board)))
        if key not in showdown_cache:
            showdown_cache[key] = evaluate(self.hole_cards[player] + self.board)
        return showdown_cache[key]

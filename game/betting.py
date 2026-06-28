from config import BIG_BET, BIG_BLIND, MAX_RAISES_PER_STREET, SMALL_BET, SMALL_BLIND


class BettingState:
    pot: int
    street: int  # 0=preflop, 1=flop, 2=turn, 3=river
    raises_this_street: int
    to_act: int  # 0 or 1
    folded: bool
    contributions: list[int]  # [p0_total_in, p1_total_in]

    def __init__(
        self,
        pot: int,
        street: int,
        raises_this_street: int,
        to_act: int,
        folded: bool,
        contributions: list[int],
        street_contrib: list[int] | None = None,
        acted: list[bool] | None = None,
    ):
        """Construct a BettingState directly. Prefer `BettingState.initial()`
        for a fresh hand, or `apply()`/`next_street()` to derive a new state."""
        self.pot = pot
        self.street = street
        self.raises_this_street = raises_this_street
        self.to_act = to_act
        self.folded = folded
        self.contributions = contributions
        self.street_contrib = (
            street_contrib if street_contrib is not None else list(contributions)
        )
        # Whether each player has voluntarily acted at the current bet level
        # this street. Forced blind posts do not count as acting -- this is
        # what preserves the big blind's preflop "option" to raise a call.
        self.acted = acted if acted is not None else [False, False]

    @classmethod
    def initial(cls) -> "BettingState":
        """A fresh preflop betting state with blinds posted, button to act."""
        return cls(
            pot=SMALL_BLIND + BIG_BLIND,
            street=0,
            raises_this_street=0,
            to_act=0,
            folded=False,
            contributions=[SMALL_BLIND, BIG_BLIND],
            street_contrib=[SMALL_BLIND, BIG_BLIND],
            acted=[False, False],
        )

    def _to_call(self) -> int:
        opponent = 1 - self.to_act
        return self.street_contrib[opponent] - self.street_contrib[self.to_act]

    def to_call(self) -> int:
        """Chips the player to act must add to match the current bet (0 if
        checking is free)."""
        return self._to_call()

    def _bet_size(self) -> int:
        return SMALL_BET if self.street in (0, 1) else BIG_BET

    def legal_actions(self) -> list[str]:
        """Legal actions for the player to act: subset of fold/call/raise.

        'fold' is illegal when there is no outstanding bet (checking is free).
        'raise' is illegal once the street's raise cap has been reached.
        """
        actions = []
        if self._to_call() > 0:
            actions.append("fold")
        actions.append("call")
        if self.raises_this_street < MAX_RAISES_PER_STREET:
            actions.append("raise")
        return actions

    def apply(self, action: str) -> "BettingState":
        """Return a new BettingState reflecting `action`. Immutable style."""
        new = BettingState(
            pot=self.pot,
            street=self.street,
            raises_this_street=self.raises_this_street,
            to_act=self.to_act,
            folded=self.folded,
            contributions=list(self.contributions),
            street_contrib=list(self.street_contrib),
            acted=list(self.acted),
        )
        if action == "fold":
            new.folded = True
            return new
        if action == "call":
            to_call = self._to_call()
            new.contributions[self.to_act] += to_call
            new.street_contrib[self.to_act] += to_call
            new.pot += to_call
            new.acted[self.to_act] = True
            new.to_act = 1 - self.to_act
            return new
        if action == "raise":
            amount = self._to_call() + self._bet_size()
            new.contributions[self.to_act] += amount
            new.street_contrib[self.to_act] += amount
            new.pot += amount
            new.raises_this_street += 1
            # A raise reopens the decision for the opponent.
            new.acted = [False, False]
            new.acted[self.to_act] = True
            new.to_act = 1 - self.to_act
            return new
        raise ValueError(f"unknown action: {action}")

    def next_street(self, street: int, to_act: int) -> "BettingState":
        """Return a new BettingState for the start of the next street."""
        return BettingState(
            pot=self.pot,
            street=street,
            raises_this_street=0,
            to_act=to_act,
            folded=self.folded,
            contributions=list(self.contributions),
            street_contrib=[0, 0],
            acted=[False, False],
        )

    def is_betting_closed(self) -> bool:
        """True once both players have acted at the current bet level and
        their contributions this street are matched."""
        return (
            self.street_contrib[0] == self.street_contrib[1]
            and self.acted[0]
            and self.acted[1]
        )

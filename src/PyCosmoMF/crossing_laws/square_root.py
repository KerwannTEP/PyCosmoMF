from dataclasses import dataclass

import numpy as np
from scipy.special import pbdv

from ..barriers.square_root import SquareRootBarrier


# First 21 roots of D_lambda(-beta) = 0, for beta = 0.5.
_LIST_LAMBDA = (
    0.64883548647663399426950134333598847,
    2.45130587281936837791807329009418587,
    4.30210501230767110285640238445659,
    6.17758735814436106743165705571391,
    8.06857850741059762450665536857675,
    9.97044754413556749758056305572001,
    11.88048275829079658927288829976882,
    13.79693761293700093996806894705785,
    15.71861008655990571051209860517466,
    17.64463148295851541578860037419103,
    19.57434999796276314895993801528410,
    21.50726181319858077841662231882466,
    23.44296798555693537651873592794859,
    25.38114623918420065982438015146938,
    27.32153181422961627725389999361268,
    29.26390405563882749816448472017377,
    31.20807677088949610179623206025564,
    33.15389113837357015690970302350632,
    35.10121038764881584086071072962674,
    37.04991573898577849476777859364168,
    38.99990325610286038342432637412465,
)

# Values of (dD_lambda(-beta)/d beta) / I_lambda
# for beta = 0.5, evaluated at the corresponding eigenvalues.
_LIST_RATIO = (
    0.6893301989651177,
    -0.48149161900463844,
    0.15889725278439407,
    -0.03396711642952703,
    0.005344048168861163,
    -0.0006633476717894139,
    0.00006787241414434156,
    -5.899558772265094e-6,
    4.4533280252818574e-7,
    -2.968813403666907e-8,
    1.7711714433421124e-9,
    -9.55788467089404e-11,
    4.706709573265571e-12,
    -2.1307944406318005e-13,
    8.924199961692922e-15,
    -3.4766116834847715e-16,
    1.265762154241105e-17,
    -4.3247106192080895e-19,
    1.391759382803799e-20,
    -4.2324649639257643e-22,
    1.2198830867041322e-23,
)


@dataclass(frozen=True)
class SquareRootFunction:
    """
    First-crossing distribution for the square-root barrier.

    Uses an eigenfunction expansion involving parabolic cylinder
    functions D_lambda(w).
    """

    barrier: SquareRootBarrier = SquareRootBarrier()
    nmax: int = 21

    def __post_init__(self):
        if not 1 <= self.nmax <= len(_LIST_LAMBDA):
            raise ValueError(
                f"nmax must be between 1 and {len(_LIST_LAMBDA)}."
            )

        if not np.isclose(self.barrier.beta, 0.5, rtol=0.0, atol=1e-14):
            raise ValueError(
                "The SquareRoot first-crossing expansion is only "
                "implemented for beta = 0.5."
            )

    def _w(self, S0: float, delta0: float) -> float:
        """Dimensionless argument of the parabolic cylinder functions."""

        if S0 <= 0:
            raise ValueError("S0 must be strictly positive.")

        return (
            np.sqrt(self.barrier.q) * self.barrier.delta_c - delta0
        ) / np.sqrt(S0)

    def __call__(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional first-crossing distribution."""

        if S <= S0:
            return 0.0

        w = self._w(S0, delta0)
        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            D_lambda = pbdv(lam, w)[0]

            value += (
                (S0 / S)**(lam / 2.0)
                * D_lambda
                * ratio
                / (2.0 * S)
            )

        return np.exp(
            (w**2 - self.barrier.beta**2) / 4.0
        ) * value
        
    f = __call__

    def fcoll(
        self,
        S: float,
        S0: float,
        delta0: float,
    ) -> float:
        """Conditional collapsed fraction."""

        if S <= S0:
            return 0.0

        w = self._w(S0, delta0)
        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            D_lambda = pbdv(lam, w)[0]

            value += (
                D_lambda
                * ratio
                / lam
                * (S0 / S)**(lam / 2.0)
            )

        return 1.0 - np.exp(
            (w**2 - self.barrier.beta**2) / 4.0
        ) * value

    def f_unconditional(self, S: float) -> float:
        """Unconditional first-crossing distribution."""

        if S <= 0:
            return 0.0

        a = np.sqrt(self.barrier.q) * self.barrier.delta_c
        x = a / np.sqrt(S)

        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            value += ratio * x**lam

        return (
            np.exp(-self.barrier.beta**2 / 4.0)
            * value
            / (2.0 * S)
        )

    def fcoll_unconditional(self, S: float) -> float:
        """Unconditional collapsed fraction."""

        if S <= 0:
            return 0.0

        a = np.sqrt(self.barrier.q) * self.barrier.delta_c
        x = a / np.sqrt(S)

        value = 0.0

        for lam, ratio in zip(
            _LIST_LAMBDA[:self.nmax],
            _LIST_RATIO[:self.nmax],
        ):
            value += ratio / lam * x**lam

        return 1.0 - np.exp(
            -self.barrier.beta**2 / 4.0
        ) * value
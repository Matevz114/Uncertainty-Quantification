from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.integrate import odeint



@dataclass
class Oscillator:
    """Model to simulate a dumped oscillator.

    Attributes
    ----------
    c: float
        Dumping coefficient.
    k: float
        Spring coefficient.
    f: float
        Forcing amplitude.
    omega: float
        Frequency.
    """

    c: float
    k: float
    f: float
    omega: float

    def discretize(
        self,
        method: str,
        y0: float,
        y1: float,
        t_grid: npt.NDArray[np.float64],
        atol: float = 1e-10,
        rtol: float = 1e-10,
    ) -> npt.NDArray[np.float64]:
        """Discretizes the oscillator according to provided initial conditions.

        Arguments
        ---------
        method: str, "euler" or "odeint"
            Method for discretizing the model.
        y0: float
            Initial position.
        y1: float
            Initial velocity.
        t_grid: npt.NDArray[np.float64]
            A grid of time points to evaluate the solution at.
        atol: float
            Absolute tolerance for discretization.
        rtol: float
            Relative tolerance for discretization.

        Returns
        -------
        positions: npt.NDArray[np.float64]
            An array of positions at discretized time points.
        """
        match method:
            case "odeint":
                return self._discretize_odeint(y0, y1, t_grid, atol, rtol)
            case "euler":
                return self._discretize_euler(y0, y1, t_grid, atol, rtol)
            case _:
                raise ValueError(f"Unknown method {method} for discretizing the model.")

    def _discretize_odeint(
        self,
        y0: float,
        y1: float,
        t_grid: npt.NDArray[np.float64],
        atol: float,
        rtol: float,
    ) -> npt.NDArray[np.float64]:
        def rhs(state, t): return self._model(state, t)
        positions = odeint(rhs, [y0, y1], t_grid, rtol=rtol, atol=atol)
        return positions[:,0]

    def _discretize_euler(
        self,
        y0: float,
        y1: float,
        t_grid: npt.NDArray[np.float64],
        _: float,
        __: float,
    ) -> npt.NDArray[np.float64]:
        # TODO: implement discretization with the Euler scheme.
        positions = [y0]
        velocities = [y1]
        dt = t_grid[1] - t_grid[0]
        for i in range(len(t_grid) - 1):
            pos = positions[i]
            vel = velocities[i]
            t = t_grid[i]

            dpos, dvel = self._model((pos, vel), t)
            y = pos + dt * dpos
            v = vel + dt * dvel

            positions.append(y)
            velocities.append(v)

        np_positions = np.array(positions)
        return np_positions

    def _model(self, state: tuple[float, float], t: float) -> tuple[float, float]:
        pos = state[0]
        vel = state[1]

        return (vel, -self.c * vel - self.k * pos + self.f * np.cos(self.omega * t))

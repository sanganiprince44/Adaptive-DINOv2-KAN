import torch
import torch.nn as nn


class BSplineBasis(nn.Module):
    """
    Cubic B-Spline Basis Generator using Cox-de Boor Recursion.

    Mathematical Definition:
    Given a knot vector T = [t_0, t_1, ..., t_m], the degree-0 B-spline basis function is defined as:
        B_{i,0}(x) = 1  if t_i <= x < t_{i+1} else 0

    For degree d >= 1, Cox-de Boor recursion computes higher-order B-splines:
        B_{i,d}(x) = (x - t_i) / (t_{i+d} - t_i) * B_{i,d-1}(x)
                   + (t_{i+d+1} - x) / (t_{i+d+1} - t_{i+1}) * B_{i+1,d-1}(x)

    Properties:
    1. Local Support: B_{i,d}(x) is non-zero only within [t_i, t_{i+d+1}].
    2. Partition of Unity: sum_i B_{i,d}(x) = 1.0 within grid domain [grid_min, grid_max].
    3. Smoothness: C^(d-1) continuous derivatives across knots.
    """

    def __init__(
        self,
        degree=3,
        num_knots=16,
        grid_min=-1.0,
        grid_max=1.0,
    ):
        """
        Args:
            degree: Spline polynomial degree (default: 3 for cubic B-splines).
            num_knots: Number of grid knots in [grid_min, grid_max].
            grid_min: Lower bound of the grid domain.
            grid_max: Upper bound of the grid domain.
        """
        super().__init__()

        self.degree = degree
        self.num_knots = num_knots
        self.grid_min = grid_min
        self.grid_max = grid_max

        grid_size = num_knots - 1
        grid = torch.linspace(grid_min, grid_max, num_knots)
        step = (grid_max - grid_min) / grid_size

        # Extend knot vector with degree-many padding knots on both boundaries
        left_padding = torch.arange(-degree, 0) * step + grid_min
        right_padding = torch.arange(1, degree + 1) * step + grid_max
        knots = torch.cat([left_padding, grid, right_padding])

        self.register_buffer("knots", knots)
        # Total basis functions for G grid intervals and degree d is G + d = num_knots + degree - 1
        self.num_basis = num_knots + degree - 1

    def forward(self, x):
        """
        Computes B-spline basis functions for input tensor x.

        Args:
            x: Input tensor of shape (B, in_features).
        Returns:
            Basis tensor of shape (B, in_features, num_basis).
        """
        # Clamp inputs to [grid_min, grid_max] for numerical domain stability
        x_clamped = torch.clamp(x, self.grid_min, self.grid_max)
        x_ext = x_clamped.unsqueeze(-1)

        # Degree 0 basis functions: B_{i,0}(x)
        bases = ((x_ext >= self.knots[:-1]) & (x_ext < self.knots[1:])).to(x.dtype)

        # Cox-de Boor recursion for degree 1 to self.degree
        for d in range(1, self.degree + 1):
            num_bases = self.knots.shape[0] - d - 1
            denom1 = self.knots[d:d + num_bases] - self.knots[:num_bases]
            denom2 = self.knots[d + 1:d + num_bases + 1] - self.knots[1:num_bases + 1]

            term1 = torch.where(
                denom1 != 0,
                (x_ext - self.knots[:num_bases]) / denom1,
                torch.zeros_like(x_ext)
            ) * bases[..., :num_bases]

            term2 = torch.where(
                denom2 != 0,
                (self.knots[d + 1:d + num_bases + 1] - x_ext) / denom2,
                torch.zeros_like(x_ext)
            ) * bases[..., 1:num_bases + 1]

            bases = term1 + term2

        return bases
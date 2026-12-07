import torch
import torch.nn as nn

from models.bspline import BSplineBasis


class KANLayer(nn.Module):
    """
    Kolmogorov-Arnold Network (KAN) Layer using B-Spline Basis Expansion.

    Mathematical Formulation:
    Unlike Multi-Layer Perceptrons (MLPs) which apply fixed activation functions
    at nodes (y = sigma(W * x + b)), a KAN layer places learnable 1D activation
    functions phi_{o,j}(x_j) on each edge connecting input feature j to output feature o:

        y_o = sum_{j=1}^{d_in} phi_{o,j}(x_j) + bias_o

    Each 1D edge function phi_{o,j}(x) is decomposed into a smooth base activation
    and a B-spline curve expansion:

        phi_{o,j}(x) = w_{base,o,j} * SiLU(x) + sum_{k=1}^{N_basis} c_{j,k,o} * B_k(x)

    Where:
    - SiLU(x) = x / (1 + exp(-x)) is the smooth residual base activation function.
    - B_k(x) are order-d B-spline basis functions evaluated over a grid of knots.
    - c_{j,k,o} are trainable B-spline linear combination coefficients.
    - w_{base,o,j} are trainable base linear activation weights.
    """

    def __init__(
        self,
        input_dim=768,
        output_dim=256,
        num_knots=16,
        degree=3,
        grid_min=-1.0,
        grid_max=1.0,
        enable_standalone_scale=True,
    ):
        """
        Args:
            input_dim: Input feature dimension.
            output_dim: Output feature dimension.
            num_knots: Number of grid knots for B-spline basis functions.
            degree: B-spline polynomial degree (default: 3 for cubic B-splines).
            grid_min: Grid domain lower bound.
            grid_max: Grid domain upper bound.
            enable_standalone_scale: If True, uses LayerNorm for input normalization.
        """
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_knots = num_knots
        self.degree = degree

        # B-spline basis generator
        self.basis = BSplineBasis(
            degree=degree,
            num_knots=num_knots,
            grid_min=grid_min,
            grid_max=grid_max,
        )

        num_basis = self.basis.num_basis

        # Input normalization for domain stability across deep layers
        self.layer_norm = nn.LayerNorm(input_dim) if enable_standalone_scale else nn.Identity()

        # 1. Base linear activation weights: w_{base,o,j} * SiLU(x)
        self.base_weight = nn.Parameter(
            torch.randn(output_dim, input_dim) * (1.0 / (input_dim ** 0.5))
        )
        self.base_activation = nn.SiLU()

        # 2. Trainable B-spline coefficients: c_{j,k,o} of shape (input_dim, num_basis, output_dim)
        self.coefficients = nn.Parameter(
            torch.randn(input_dim, num_basis, output_dim) * 0.01
        )

        # 3. Layer bias: shape (output_dim)
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, input_dim).
        Returns:
            Output tensor of shape (B, output_dim).
        """
        if x.dim() != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input shape (B, {self.input_dim}), got {x.shape}"
            )

        # Normalize input for domain stability
        x_norm = self.layer_norm(x)

        # 1. Base activation term: (B, input_dim) -> (B, output_dim)
        base_output = torch.matmul(self.base_activation(x_norm), self.base_weight.t())

        # 2. Evaluate B-spline basis functions: (B, input_dim, num_basis)
        basis_eval = self.basis(x_norm)

        # 3. Multiply basis with learnable spline coefficients:
        # (B, input_dim, num_basis) x (input_dim, num_basis, output_dim) -> (B, output_dim)
        spline_output = torch.einsum(
            "bik,iko->bo",
            basis_eval,
            self.coefficients
        )

        # Total KAN layer output
        output = base_output + spline_output + self.bias

        return output
from einops import rearrange, reduce, repeat, einsum
import torch
from torch import nn


class Linear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        in_features: int final dimension of the input
        out_features: int final dimension of the output
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype

        self.W = self._init_params()

    def _init_params(self) -> torch.nn.Parameter:
        params = nn.Parameter(
            torch.empty(
                [self.out_features, self.in_features],
                dtype=self.dtype,
                device=self.device,
            )
        )
        std = (2 / (self.in_features + self.out_features)) ** 0.5
        nn.init.trunc_normal_(params, mean=0, std=std, a=-3 * std, b=3 * std)
        return params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")


class Embedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        num_embeddings: int Size of the vocabulary
        embedding_dim: int Dimension of the embedding vectors, i.e., d_model
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype

        self.E = self._init_params()

    def _init_params(self) -> nn.Parameter:
        params = nn.Parameter(
            torch.empty(
                [self.num_embeddings, self.embedding_dim],
                dtype=self.dtype,
                device=self.device,
            )
        )
        nn.init.trunc_normal_(params, mean=0, std=1, a=-3, b=3)
        return params

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        return self.E[x]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        d_model: int Hidden dimension of the model
        eps: float = 1e-5 Epsilon value for numerical stability
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype

        self.g = self._init_params()

    def _init_params(self) -> nn.Parameter:
        params = torch.ones(self.d_model, dtype=self.dtype, device=self.device)
        return nn.Parameter(params)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)  # upcast for squaring
        mean_square = reduce(x**2, "... d_model -> ...", "mean")
        rms_inv = torch.rsqrt(mean_square + self.eps)
        result = einsum(x, self.g, rms_inv, "... d_model, d_model, ... -> ... d_model")
        return result.to(in_dtype)


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """Given the weights of a SwiGLU network, return
        the output of your implementation with these weights.

        Args:
            d_model (int): Dimensionality of the feedforward input and output.
            d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
            device: torch.device | None = None Device to store the parameters on
            dtype: torch.dtype | None = None Data type of the parameters

        Returns:
            Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
        """
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype

        self.silu = SiLU()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.silu(self.w1(x)) * self.w3(x))

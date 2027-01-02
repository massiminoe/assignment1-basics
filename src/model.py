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

"""SASRec sequential recommendation model."""

import torch
import torch.nn as nn


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommendation model."""

    def __init__(
        self,
        num_items: int,
        max_sequence_length: int = 50,
        embedding_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        if num_items <= 1:
            raise ValueError("num_items must include padding and at least one product.")

        if max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive.")

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        if num_layers < 1:
            raise ValueError("num_layers must be positive.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")

        self.num_items = num_items
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim

        self.item_embedding = nn.Embedding(
            num_items,
            embedding_dim,
            padding_idx=0,
        )

        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim,
        )

        self.embedding_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.output_norm = nn.LayerNorm(embedding_dim)

        self.output_bias = nn.Parameter(torch.zeros(num_items))

        self.output_layer = nn.Linear(
            embedding_dim,
            num_items,
            bias=False,
        )

        # Tie input and output product embeddings.
        self.output_layer.weight = self.item_embedding.weight

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize learnable parameters."""

        nn.init.normal_(
            self.item_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def encode(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Encode product sequences into contextual representations."""

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch_size, sequence_length)."
            )

        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long.")

        batch_size, sequence_length = input_ids.shape

        if sequence_length == 0:
            raise ValueError("Input sequences cannot be empty.")

        if sequence_length > self.max_sequence_length:
            raise ValueError("Input exceeds maximum sequence length.")

        if torch.any(input_ids < 0) or torch.any(
            input_ids >= self.num_items
        ):
            raise ValueError("Input contains IDs outside the vocabulary.")

        padding_mask = input_ids.eq(0)

        if torch.any(padding_mask.all(dim=1)):
            raise ValueError("Each sequence must contain at least one product.")

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)

        hidden_states = (
            self.item_embedding(input_ids)
            + self.position_embedding(positions)
        )

        hidden_states = self.embedding_dropout(hidden_states)

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )

        hidden_states = self.encoder(
            hidden_states,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        return self.output_norm(hidden_states)

    def score_items(
        self,
        hidden_states: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Score selected candidate products without full-catalog logits."""

        if item_ids.dtype != torch.long:
            raise TypeError("item_ids must have dtype torch.long.")

        if torch.any(item_ids <= 0) or torch.any(
            item_ids >= self.num_items
        ):
            raise ValueError("Candidate IDs must be valid non-padding IDs.")

        candidate_embeddings = self.item_embedding(item_ids)

        scores = (
            hidden_states.unsqueeze(-2) * candidate_embeddings
        ).sum(dim=-1)

        return scores + self.output_bias[item_ids]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Generate full-catalog logits for each sequence position."""

        hidden_states = self.encode(input_ids)

        logits = self.output_layer(hidden_states) + self.output_bias

        logits[..., 0] = float("-inf")

        return logits
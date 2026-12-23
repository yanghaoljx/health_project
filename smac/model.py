"""S-MAC prediction network and training objective.

Each row represents one examination. Chronological age is supplied only to
the loss function. Feature group order defines the order of the system heads.
"""

import torch
from torch import nn
from torch.nn import functional as F


SYSTEMS = (
    "metabolic", "cardiovascular", "kidney", "liver",
    "inflammation", "hematology", "body_function",
)
TEXT_DIM = 2560


def mlp(n, hidden, out):
    return nn.Sequential(
        nn.Linear(n, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, out)
    )


class ReferenceClock(nn.Module):
    """Seven system encoders, a shared branch and eight age predictions.

    Set ablation to "no_text" or "no_shared_specific" before training the
    corresponding comparison model. The default is the full model.
    """

    def __init__(self, name, prep):
        super().__init__()
        if name != "multisystem" or tuple(prep["groups"]) != SYSTEMS:
            raise ValueError("Expected the seven S-MAC systems in model order.")
        self.name = name
        self.ablation = "full"
        self.groups = [list(g) for g in prep["groups"].values()]
        columns = sorted(j for g in self.groups for j in g)
        if not all(self.groups) or columns != list(range(len(prep["features"]))):
            raise ValueError("Every measurement must belong to exactly one system.")
        if prep["text_dim"] != TEXT_DIM:
            raise ValueError("Expected 2,560-dimensional report embeddings.")

        d = 32
        self.encoders = nn.ModuleList(mlp(2 * len(g), 64, d) for g in self.groups)
        self.text = mlp(TEXT_DIM, 128, d)
        self.text_projects = nn.ModuleList(nn.Linear(d, d) for _ in self.groups)
        self.text_gates = nn.ModuleList(nn.Linear(2 * d, d) for _ in self.groups)
        self.shared = mlp(d + 2, 64, d)
        self.shared_projection = nn.Linear(d, d, bias=False)
        self.specific = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
            for _ in self.groups
        )
        self.system_heads = nn.ModuleList(mlp(2 * d, 32, 1) for _ in self.groups)
        self.decoders = nn.ModuleList(nn.Linear(d, len(g)) for g in self.groups)
        self.gate = mlp(2 * d + 1, 32, 1)
        self.head = mlp(2 * d, 64, 1)

    def forward(self, x, mask, context, text):
        """Use standardized values, observation masks, sex context and unit vectors.

        Return standardized whole-body ages [B], system ages [B, 7] and the
        scalar weighted auxiliary loss. The latter is zero in evaluation mode.
        """
        if self.ablation not in ("full", "no_text", "no_shared_specific"):
            raise ValueError("Unknown S-MAC variant.")
        t = self.text(text * TEXT_DIM**0.5)
        if self.ablation == "no_text":
            t = torch.zeros_like(t)
        if self.training:
            # Drop a complete projected report for a random subset of examples.
            t = t * (torch.rand(len(x), 1, device=x.device) > 0.1)

        hidden, availability, targets = [], [], []
        for g, encoder, project, gate in zip(
            self.groups, self.encoders, self.text_projects, self.text_gates
        ):
            observed = mask[:, g]
            held = ((torch.rand_like(observed) < 0.1) * observed
                    if self.training else torch.zeros_like(observed))
            visible = observed - held
            h = encoder(torch.cat([x[:, g] * visible, visible], dim=1))
            if self.ablation != "no_text":
                h = h + torch.sigmoid(gate(torch.cat([h, t], dim=1))) * project(t)
            hidden.append(h)
            availability.append(observed.mean(1))
            targets.append(held)

        h = torch.stack(hidden, dim=1)
        shared = self.shared(torch.cat([h.mean(1), context], dim=1))
        if self.ablation == "no_shared_specific":
            # Keep the sex context and preserve the original training RNG order.
            shared = self.shared(torch.cat([torch.zeros_like(h.mean(1)), context], dim=1))
            specific = h
        else:
            specific = torch.stack([
                encoder(h[:, i] - self.shared_projection(shared))
                for i, encoder in enumerate(self.specific)
            ], dim=1)

        shared_head = F.dropout(shared, 0.25, training=self.training)
        system_age = torch.cat([
            head(torch.cat([shared_head, specific[:, i]], dim=1))
            for i, head in enumerate(self.system_heads)
        ], dim=1)
        a = torch.stack(availability, dim=1)
        gate_input = torch.cat(
            [shared[:, None].expand_as(specific), specific, a[:, :, None]], dim=2
        )
        weights = self.gate(gate_input).squeeze(2).softmax(1)
        pooled = (weights[:, :, None] * specific).sum(1)
        global_age = self.head(torch.cat([shared, pooled], dim=1)).squeeze(1)

        aux = x.new_zeros(())
        if self.training:
            z = (shared - shared.mean(0)) / (shared.std(0, unbiased=False) + 1e-4)
            for i, (g, decoder) in enumerate(zip(self.groups, self.decoders)):
                s = specific[:, i]
                s = (s - s.mean(0)) / (s.std(0, unbiased=False) + 1e-4)
                if self.ablation != "no_shared_specific":
                    cross = z.T @ s / len(x)
                    aux = aux + 0.01 * cross.square().mean() / len(self.groups)
                # Reconstruct only observed measurements held out in this pass.
                held = targets[i]
                error = (decoder(specific[:, i]) - x[:, g]).square()
                aux = aux + 0.05 * (error * held).sum() / held.sum().clamp_min(1) / len(self.groups)
        return global_age, system_age, aux


def age_loss(p, s, aux, standardized_age):
    """Whole-body Huber + weighted system Huber + reconstruction and decorrelation."""
    if p.ndim != 1 or standardized_age.shape != p.shape or s.shape != (len(p), len(SYSTEMS)):
        raise ValueError("Expected body and target vectors and seven system predictions per row.")
    target = standardized_age[:, None].expand_as(s)
    return F.huber_loss(p, standardized_age) + aux + 0.3 * F.huber_loss(s, target)

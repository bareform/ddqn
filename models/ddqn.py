import torch
import torch.nn as nn

class DDQN(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        depth: int,
        W: int,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(state_dim, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        layers = [
            nn.Linear(64 * 7 * 7, W),
            nn.ReLU(),
        ]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(W, W), nn.ReLU()))
        layers.append(nn.Linear(W, action_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.ndim == 3:
            input = input.unsqueeze(0)
        features = self.features(input.float() / 255.0)
        return self.layers(features)

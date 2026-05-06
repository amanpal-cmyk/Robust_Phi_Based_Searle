import torch.nn as nn
# ─────────────────────────────────────────────
# Phi model
# ─────────────────────────────────────────────
class Phi(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),   # 0
            nn.GELU(),                           # 1  <- layer1 hook
            nn.Dropout(dropout),                 # 2
            nn.Linear(hidden_dim, hidden_dim),   # 3
            nn.GELU(),                           # 4  <- layer2 hook
            nn.Dropout(dropout),                 # 5
            nn.Linear(hidden_dim, output_dim),   # 6
        )

    def forward(self, x):
        return self.layers(x)

class Phi_Student(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),    # 0
            nn.GELU(),                           # 1  <- layer1 hook
            nn.Dropout(dropout),                 # 2
            nn.Linear(hidden_dim, hidden_dim),   # 3
            nn.GELU(),                           # 4  <- layer2 hook
            nn.Dropout(dropout),                 # 5
            nn.Linear(hidden_dim, output_dim),   # 6
            nn.GELU(),
            nn.Linear(output_dim, output_dim),   # 7
        )

    def forward(self, x):
        return self.layers(x)





# ─────────────────────────────────────────────
# Hook container
# ─────────────────────────────────────────────
class FeatureHooks:
    def __init__(self, model: Phi, DIST_APPLY_AT_LAYER_OUT):
        self.layer1 = None
        self.layer2 = None
        for at_lyr_out in DIST_APPLY_AT_LAYER_OUT:
          model.layers[at_lyr_out].register_forward_hook(self._hook(at_lyr_out))          

    def _hook(self, idx):
        def fn(_, __, output):
            if idx == 1:
                self.layer1 = output
            else:
                self.layer2 = output
        return fn
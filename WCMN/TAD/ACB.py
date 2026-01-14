import torch.nn as nn

class MaskMambaBlock(nn.Module):
    def __init__(
        self,
        n_embd,                # dimension of the input features (C)
        kernel_size=4,         # mamba conv kernel size
        n_ds_stride=1,         # downsampling stride for the current layer
        drop_path_rate=0.3,    # drop path rate
        use_mamba_type="dbm"
    ) -> None:
        super().__init__()

        # --------- Multi-scale Conv (k=3/5/7) before Mamba ---------
        # Input/Output shape for conv branches: [B, C, T] -> [B, C, T]
        self.pre_conv3 = nn.Conv1d(n_embd, n_embd, kernel_size=3, padding=1, bias=False)
        self.pre_conv5 = nn.Conv1d(n_embd, n_embd, kernel_size=5, padding=2, bias=False)
        self.pre_conv7 = nn.Conv1d(n_embd, n_embd, kernel_size=7, padding=3, bias=False)

        # Optional: lightweight normalization + activation per branch (recommended)
        self.pre_ln3 = nn.LayerNorm(n_embd)
        self.pre_ln5 = nn.LayerNorm(n_embd)
        self.pre_ln7 = nn.LayerNorm(n_embd)
        self.pre_act = nn.ReLU(inplace=True)

        # Concat along channel dim => [B, 3C, T], then project back to [B, C, T]
        self.pre_fc = nn.Conv1d(3 * n_embd, n_embd, kernel_size=1, bias=True)

        # --------- Mamba backbone ---------
        if use_mamba_type == 'dbm':
            self.mamba = DBM(n_embd, d_conv=kernel_size, use_fast_path=True, expand=1)
        elif use_mamba_type == "vim":
            self.mamba = ViM(n_embd, d_conv=kernel_size, bimamba_type="v2", use_fast_path=True)
        else:
            raise NotImplementedError

        # Downsample
        if n_ds_stride > 1:
            self.downsample = MaxPooler(kernel_size=3, stride=2, padding=1)
        else:
            self.downsample = None

        # LayerNorm for token dim (operate on [B, T, C])
        self.norm = nn.LayerNorm(n_embd)

        # Drop path
        if drop_path_rate > 0.0:
            self.drop_path = AffineDropPath(n_embd, drop_prob=drop_path_rate)
        else:
            self.drop_path = nn.Identity()

    def _branch_ln_relu(self, y: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
        """
        y: [B, C, T] -> transpose to [B, T, C] for LayerNorm -> back to [B, C, T]
        """
        y = y.transpose(1, 2)      # [B, T, C]
        y = ln(y)
        y = self.pre_act(y)
        y = y.transpose(1, 2)      # [B, C, T]
        return y

    def forward(self, x, mask):
        """
        Args:
            x:    [B, C, T]
            mask: broadcastable to x (e.g., [B, 1, T] or [B, C, T])
        Returns:
            x, mask
        """
        res = x  # residual: [B, C, T]

        # --------- Multi-scale Conv + concat + FC (compress) ---------
        y3 = self._branch_ln_relu(self.pre_conv3(x), self.pre_ln3)  # [B, C, T]
        y5 = self._branch_ln_relu(self.pre_conv5(x), self.pre_ln5)  # [B, C, T]
        y7 = self._branch_ln_relu(self.pre_conv7(x), self.pre_ln7)  # [B, C, T]

        y = torch.cat([y3, y5, y7], dim=1)   # [B, 3C, T]
        x = self.pre_fc(y)                   # [B, C, T]

        # --------- Mamba ---------
        x_ = x.transpose(1, 2)               # [B, T, C]
        x_ = self.norm(x_)
        x_ = self.mamba(x_).transpose(1, 2)  # back to [B, C, T]

        # Apply mask
        x = x_ * mask.to(x_.dtype)

        # Residual + drop path
        x = res + self.drop_path(x)

        # Downsample (if used)
        if self.downsample is not None:
            x, mask = self.downsample(x, mask)

        return x, mask
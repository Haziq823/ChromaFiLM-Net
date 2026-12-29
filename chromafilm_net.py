import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def make_gn(c: int) -> nn.GroupNorm:
    for g in (16, 8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class ScaleInvariantBeerLambertStem(nn.Module):
    """FP32 white-point + shared-energy scale-invariant Beer-Lambert unmixing stem."""
    def __init__(self, learnable: bool = True, stain_jitter: bool = True):
        super().__init__()
        M_rj = torch.tensor([
            [0.650, 0.704, 0.286],  # Hematoxylin
            [0.072, 0.990, 0.105],  # Eosin / residual
            [0.268, 0.570, 0.776],  # DAB
        ], dtype=torch.float32)
        M_rj = F.normalize(M_rj, p=2, dim=1)
        self.register_buffer("M_rj", M_rj)
        self.learnable = learnable
        self.stain_jitter = stain_jitter
        self.delta_M = nn.Parameter(torch.zeros_like(M_rj)) if learnable else None

    def get_stain_matrix(self) -> torch.Tensor:
        if self.learnable:
            M = self.M_rj + 0.10 * torch.tanh(self.delta_M)
            return F.normalize(M, p=2, dim=1)
        return self.M_rj

    def physics_reg_loss(self) -> torch.Tensor:
        if not self.learnable:
            return torch.tensor(0.0, device=self.M_rj.device)
        return F.mse_loss(self.get_stain_matrix(), self.M_rj)

    def forward(self, rgb: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            rgb_f = rgb.float().clamp(1e-4, 1.0)
            B = rgb_f.shape[0]

            i0 = torch.quantile(rgb_f.flatten(2), 0.98, dim=-1).view(B, 3, 1, 1).clamp(0.55, 1.0)
            od = -torch.log10((rgb_f / i0).clamp(1e-4, 1.0))

            M = self.get_stain_matrix().float()
            M_inv = torch.linalg.inv(M + 1e-4 * torch.eye(3, device=M.device, dtype=torch.float32))
            stains = torch.einsum("bchw,cd->bdhw", od, M_inv).clamp(min=0.0, max=3.5)
            H_od = stains[:, 0:1]
            DAB_od = stains[:, 2:3]

            if self.training and self.stain_jitter:
                log_alpha = torch.empty((B, 1, 1, 1), device=rgb.device).uniform_(math.log(0.4), math.log(4.0))
                alpha = torch.exp(log_alpha)
                j_h = torch.empty((B, 1, 1, 1), device=rgb.device).uniform_(0.82, 1.18)
                j_dab = torch.empty((B, 1, 1, 1), device=rgb.device).uniform_(0.85, 1.15)
                H_od = (H_od * alpha * j_h).clamp(0.0, 4.0)
                DAB_od = (DAB_od * alpha * j_dab).clamp(0.0, 4.0)
                od = (od * alpha).clamp(0.0, 4.0)

            total_stain = (H_od + DAB_od).float()
            S = torch.quantile(total_stain.flatten(2), 0.90, dim=-1).view(B, 1, 1, 1).clamp(min=0.03)

            H_norm = (H_od / S).clamp(0.0, 3.0)
            D_norm = (DAB_od / S).clamp(0.0, 3.0)
            L_norm = (od.mean(dim=1, keepdim=True) / S).clamp(0.0, 3.0)
            R_dab = DAB_od / (total_stain + 0.15 * S)

            morph_in = torch.cat([H_norm - 0.50, L_norm - 0.50, H_norm - L_norm], dim=1)
            chroma_in = torch.cat([D_norm - 0.30, R_dab - 0.30, D_norm - H_norm], dim=1)
            return morph_in, chroma_in


class DepthwiseSepBlockGN(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False),
            make_gn(in_c),
            nn.GELU(),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            make_gn(out_c),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BidirectionalCrossChromaticFiLM(nn.Module):
    def __init__(self, c_m: int, c_c: int):
        super().__init__()
        self.m_to_c = nn.Sequential(
            nn.Conv2d(c_m, c_c, 1, bias=False),
            make_gn(c_c),
            nn.GELU(),
            nn.Conv2d(c_c, 2 * c_c, 3, padding=1),
        )
        self.c_to_m = nn.Sequential(
            nn.Conv2d(c_c, c_m, 1, bias=False),
            make_gn(c_m),
            nn.GELU(),
            nn.Conv2d(c_m, 2 * c_m, 3, padding=1),
        )
        nn.init.zeros_(self.m_to_c[-1].weight)
        nn.init.zeros_(self.m_to_c[-1].bias)
        nn.init.zeros_(self.c_to_m[-1].weight)
        nn.init.zeros_(self.c_to_m[-1].bias)

    def forward(self, f_m: torch.Tensor, f_c: torch.Tensor):
        gc, bc = self.m_to_c(f_m).chunk(2, dim=1)
        gm, bm = self.c_to_m(f_c).chunk(2, dim=1)
        f_c_out = f_c * (1.0 + 0.5 * torch.tanh(gc)) + 0.5 * bc
        f_m_out = f_m * (1.0 + 0.5 * torch.tanh(gm)) + 0.5 * bm
        return f_m_out, f_c_out


class SpatialAttnGeMPool(nn.Module):
    def __init__(self, in_c: int, p_init: float = 2.0):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(in_c, max(in_c // 4, 32), 1),
            nn.GELU(),
            nn.Conv2d(max(in_c // 4, 32), 1, 1),
        )
        self.p = nn.Parameter(torch.tensor(p_init, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, C, H, W = xf.shape
            w = torch.softmax(self.attn(xf).view(B, 1, H * W), dim=-1)
            z_attn = (xf.view(B, C, H * W) * w).sum(dim=-1)
            p = self.p.clamp(1.0, 4.0)
            z_gem = xf.relu().clamp(1e-4, 50.0).pow(p).mean(dim=(2, 3)).pow(1.0 / p)
            return torch.cat([z_attn, z_gem], dim=-1)


class ChromaFiLMNet(nn.Module):
    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        learnable_unmix: bool = True,
        use_film: bool = True,
        use_uncertainty: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.use_film = use_film
        self.use_uncertainty = use_uncertainty

        self.stem = ScaleInvariantBeerLambertStem(learnable=learnable_unmix, stain_jitter=True)
        self.morph_enc = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(2, 3, 4))
        _, cm3, cm4 = self.morph_enc.feature_info.channels()

        self.c_s1 = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            make_gn(24),
            nn.GELU(),
        )
        self.c_s2 = DepthwiseSepBlockGN(24, 32, stride=2)
        self.c_s3 = DepthwiseSepBlockGN(32, 48, stride=2)
        self.c_s4 = DepthwiseSepBlockGN(48, 80, stride=2)
        self.c_s5 = DepthwiseSepBlockGN(80, 128, stride=2)

        if use_film:
            self.film_16 = BidirectionalCrossChromaticFiLM(cm3, 80)
            self.film_32 = BidirectionalCrossChromaticFiLM(cm4, 128)

        self.fuse_proj = nn.Sequential(
            nn.Conv2d(cm4 + 128, 256, 1, bias=False),
            make_gn(256),
            nn.GELU(),
        )
        self.pool = SpatialAttnGeMPool(256)
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(0.20),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.mu_head = nn.Linear(128, 1)
        self.logvar_head = nn.Linear(128, 1) if use_uncertainty else None

    def forward(self, rgb: torch.Tensor):
        morph_in, chroma_in = self.stem(rgb)
        _, m3, m4 = self.morph_enc(morph_in)
        c = self.c_s3(self.c_s2(self.c_s1(chroma_in)))
        c3 = self.c_s4(c)
        if self.use_film:
            m3, c3 = self.film_16(m3, c3)
        c4 = self.c_s5(c3)
        if self.use_film:
            m4, c4 = self.film_32(m4, c4)

        fused = self.fuse_proj(torch.cat([m4, c4], dim=1))
        emb = self.pool(fused)
        h = self.head(emb.float())
        mu = torch.sigmoid(self.mu_head(h)).squeeze(-1)
        logvar = (
            self.logvar_head(h).squeeze(-1).clamp(-6.0, 0.5)
            if self.use_uncertainty
            else torch.full_like(mu, -4.0)
        )
        return mu, logvar


def chromafilm_loss(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    model: ChromaFiLMNet,
    use_uncertainty: bool = True,
) -> torch.Tensor:
    mu_f, y_f = mu.float(), target.float()
    l_reg = F.smooth_l1_loss(mu_f, y_f, beta=0.04)

    mt, mp = y_f.mean(), mu_f.mean()
    vt, vp = y_f.var(unbiased=False), mu_f.var(unbiased=False)
    cov = ((y_f - mt) * (mu_f - mp)).mean()
    ccc = (2.0 * cov) / (vt + vp + (mt - mp) ** 2 + 1e-6)
    l_ccc = 1.0 - ccc

    if use_uncertainty:
        lv_f = logvar.float()
        var = torch.exp(lv_f)
        nll = 0.5 * (lv_f + ((y_f - mu_f) ** 2) / (var + 1e-6))
        l_unc = (var.detach().pow(0.5) * nll).mean()
    else:
        l_unc = 0.0

    l_phys = model.stem.physics_reg_loss()
    return l_reg + 0.30 * l_ccc + 0.12 * l_unc + 0.05 * l_phys

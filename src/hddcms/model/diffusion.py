import math
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import BIN_WIDTH, MZ_MAX, MZ_MIN, ModelConfig
from .encoder import GraphNeuralNetwork
from .modules import FiLM
from .reverse_diffusion import ReverseDiffusionUNet


# ---- utilities ----
def select_top_k(mz, intensity, k=5):
    if intensity.dim() == 1:
        intensity = intensity.unsqueeze(0)
    if mz.dim() == 1:
        mz = mz.unsqueeze(0)
    B, N = intensity.shape
    if mz.size(0) != B:
        if mz.size(0) == 1:
            mz = mz.expand(B, -1)
        else:
            raise ValueError(f"[select_top_k] Batch size mismatch: mz {mz.size()}, intensity {intensity.size()}")
    k = min(k, N)
    topk_intensity, indices = torch.topk(intensity, k=k, dim=-1)
    # Indices come from `intensity`'s own index space; clamping turns a
    # caller's length mismatch into finite wrong values, not a crash mid-run.
    indices = indices.clamp_max(mz.size(1) - 1)
    selected_mz = torch.gather(mz, 1, indices)
    return selected_mz, topk_intensity


def align_tensor(tensor, target_tensor, mode="nearest"):
    while tensor.dim() < target_tensor.dim():
        tensor = tensor.unsqueeze(0)
    if tensor.size(0) != target_tensor.size(0):
        tensor = tensor.expand(target_tensor.size(0), *tensor.shape[1:])
    if tensor.dim() == 2:
        if tensor.size(1) != target_tensor.size(1):
            tensor = F.interpolate(tensor.unsqueeze(1), size=target_tensor.size(1), mode=mode).squeeze(1)
    elif tensor.dim() == 3:
        if tensor.size(1) != target_tensor.size(1):
            tensor = F.interpolate(
                tensor.permute(0, 2, 1),
                size=target_tensor.size(1),
                mode=mode
            ).permute(0, 2, 1)
        if tensor.size(2) != target_tensor.size(2):
            tensor = F.interpolate(tensor, size=target_tensor.size(2), mode=mode)
    return tensor


def compute_complexity(molecular_sizes, adjacencies, dependency):
    batch_size = molecular_sizes.size(0)
    complexity = []
    for i in range(batch_size):
        n_atoms = molecular_sizes[i].item()
        adj = adjacencies[i]
        num_edges = adj.sum().item() / 2
        density = num_edges / (n_atoms + 1e-6)
        frag_factor = 1.0 - dependency[i].mean().item()
        score = (n_atoms / 50) * 0.4 + (density / 4) * 0.4 + frag_factor * 0.2
        complexity.append(min(score, 1.0))
    return torch.tensor(complexity, device=molecular_sizes.device)


def _expand_batch_to(t: torch.Tensor, B: int) -> torch.Tensor:
    if t.dim() == 1:
        t = t.unsqueeze(0)  # (1, N)
    if t.size(0) == 1 and B > 1:
        t = t.expand(B, *t.shape[1:])
    return t


def custom_noise_like(x, mode='gaussian', alpha=None, normalize=True):
    if alpha is None:
        alpha = 0.5
    if mode == 'gaussian':
        noise = torch.randn_like(x)
    elif mode == 'laplace':
        noise = torch.distributions.Laplace(0, 1).sample(x.shape).to(x.device)
    elif mode == 'exponential':
        noise = torch.distributions.Exponential(1.0).sample(x.shape).to(x.device) - 1.0
    elif mode == 'gamma':
        noise = torch.distributions.Gamma(2.0, 1.0).sample(x.shape).to(x.device) - 2.0
    elif mode == 'lognormal':
        noise = torch.distributions.LogNormal(0.0, 1.0).sample(x.shape).to(x.device) - math.exp(0.5)
    elif mode == 'hybrid_gamma':
        gamma = torch.distributions.Gamma(2.0, 1.0).sample(x.shape).to(x.device) - 2.0
        gaussian = torch.randn_like(x)
        noise = alpha * gamma + (1 - alpha) * gaussian
    elif mode == 'hybrid_laplace':
        laplace = torch.distributions.Laplace(0, 1).sample(x.shape).to(x.device)
        gaussian = torch.randn_like(x)
        noise = alpha * gaussian + (1 - alpha) * laplace
    elif mode == 'hybrid_exponential':
        exponential = torch.distributions.Exponential(1.0).sample(x.shape).to(x.device) - 1.0
        gaussian = torch.randn_like(x)
        noise = alpha * gaussian + (1 - alpha) * exponential
    else:
        raise ValueError(f"Unknown noise mode: {mode}")
    if normalize:
        noise = (noise - noise.mean()) / (noise.std() + 1e-6)
    return noise


# ---- model ----
class HDDCMS(nn.Module):
    """Hierarchical dual-decoder conditional mass-spectrum model.

    A graph encoder produces a molecular representation that conditions a
    shortened reverse-diffusion path over a fixed-length nominal-mass grid.
    Two decoding heads produce the spectrum: a gated intensity head and a
    reverse-direction head over neutral-loss positions. Peak positions are
    refined by a parameter-free three-point parabolic mass correction.

    Parameters
    ----------
    N_fingerprints:
        Size of the fingerprint vocabulary produced by preprocessing.
    cfg:
        Model settings. Use :func:`hddcms.config.model_config_for` to obtain
        the configuration for a data partition.
    device:
        Torch device the module is placed on.
    """

    def __init__(self, N_fingerprints, cfg: ModelConfig, device):
        super().__init__()
        self.cfg = cfg
        # Bound locally so the construction below reads as plain settings.
        dim = cfg.dim
        num_layers = cfg.num_layers
        latent_dim = cfg.latent_dim
        feature_dim = cfg.feature_dim
        noise_mode = cfg.noise_mode
        loss_mode = cfg.loss_mode
        mz_min = cfg.mz_min
        mz_max = cfg.mz_max
        multi_step_training = cfg.multi_step_training
        num_steps = cfg.num_steps
        normalize_pred_intensity = cfg.normalize_pred_intensity
        use_dynamic_schedule = cfg.use_dynamic_schedule
        schedule_a = cfg.schedule_a
        schedule_e0 = cfg.schedule_e0
        dynamic_schedule_weight = cfg.dynamic_schedule_weight
        self.device = device
        self.current_epoch = 0
        self.total_epochs = 100

        # w(e) = sigmoid(a * (e/E - e0)) anneals the shape term from Wasserstein-1
        # (position-aware) to KL (magnitude-aware). e0 offsets the transition so
        # training starts Wasserstein-dominated; sigmoid(a*e/E) would start at 0.5.
        self.use_dynamic_schedule = use_dynamic_schedule
        self.schedule_a = schedule_a
        self.schedule_e0 = schedule_e0
        self.dynamic_schedule_weight = dynamic_schedule_weight

        # feature_dim must match the descriptor width preprocessing emits.
        self.encoder = GraphNeuralNetwork(N_fingerprints, dim, num_layers, num_layers, device, feature_dim=feature_dim)
        self.feature_fc = nn.Linear(feature_dim, 50)
        self.linear_proj = nn.Linear(dim + 50, latent_dim)
        self.reverse_diffusion = ReverseDiffusionUNet(latent_dim=latent_dim, target_dim=latent_dim)

        # Conditions on the pooled mol_summary rather than the raw dependency
        # tensor, which is zeroed at inference.
        self.molecule_film = FiLM(latent_dim, in_channels=latent_dim)

        self.noise_mode = noise_mode
        self.loss_mode = loss_mode
        self.mz_min = mz_min
        self.mz_max = mz_max

        # The spectrum is n_bins tokens on the grid the metrics score against, each
        # predicting an intensity at its own known m/z, so prediction and reference
        # are index-aligned and no assignment step is needed. mz_min/mz_max below
        # only clamp raw output; they do not size the decoder.
        self.n_bins = int(round((MZ_MAX - MZ_MIN) / BIN_WIDTH)) + 1
        self.register_buffer("mz_grid_tensor", MZ_MIN + BIN_WIDTH * torch.arange(self.n_bins, dtype=torch.float32))

        # Attention-pooling of the per-atom embeddings into a single
        # per-molecule summary vector, at latent_dim width (post-fusion).
        self.mol_pool_attn = nn.Linear(latent_dim, 1)
        # Per-bin identity, seeded into z before diffusion (see forward()): the
        # Transformer has no other source of bin order.
        self.bin_embed = nn.Embedding(self.n_bins, latent_dim)

        # Independent per-bin regression, non-negative and unbounded. No cross-bin
        # normalisation, so sparsity is learned from the sparse target rather than
        # imposed by a competitive activation.
        self.decoder_I_dense = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, 1)
        )
        # Corpus-wide "how often is this bin a peak" prior, kept separate from the
        # decoder. Folded in, the same weights would carry both the generic EI
        # prior and the per-molecule deviation, collapsing onto generic low-mass bins.
        self.bin_baseline = nn.Parameter(torch.zeros(self.n_bins))
        # Softplus is positive everywhere, so empty bins keep some intensity without
        # explicit pressure. L1 on the raw intensity acts per bin, with no cross-bin
        # competition.
        self.w_sparsity = cfg.w_sparsity

        # Precomputed (n_bins, n_bins) m/z distance matrix so the per-step loss is one
        # masked-min reduction. Same grid as the evaluation metrics.
        self.register_buffer(
            "_bin_pairwise_dist",
            (self.mz_grid_tensor.unsqueeze(0) - self.mz_grid_tensor.unsqueeze(1)).abs(),
        )

        # Hurdle form: I_dense = sigmoid(gate) * softplus(I_logit), so existence and
        # magnitude are decoded separately and empty bins can reach exactly zero.
        # predicted_intensity_logit_list stays pre-gate for the top-1 term.
        self.use_gated_intensity_decoder = cfg.use_gated_intensity_decoder
        self.decoder_gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, 1)
        )
        # sigmoid(2.0)=0.88 starts the gate near-open. A zero init lets it collapse to
        # "close everything", which is cheap under a sparse target before the
        # magnitude head has learned anything worth opening for.
        gate_bias_init = cfg.gate_bias_init
        nn.init.constant_(self.decoder_gate[-1].bias, gate_bias_init)



        # Dense bins alone emit only integer m/z. Reference m/z in this corpus are
        # integers, so there is no sub-integer target to fit a learned head against;
        # instead each local maximum gets the standard parabolic vertex offset over
        # its two neighbours, bounded to +/-0.5 Da so it cannot cross into the next bin.
        self.mz_residual_max = 0.5

        self.w_top1_ce = cfg.w_top1_ce




        # Peak precision/recall/F1 rest on a hard threshold -- a bin counts as
        # predicted iff it exceeds floor_margin_frac of the top peak -- and no other
        # term is aware of it. This hinge puts a margin around that boundary.
        self.use_floor_margin_loss = cfg.use_floor_margin_loss
        self.floor_margin_frac = cfg.floor_margin_frac
        self.floor_margin_width = cfg.floor_margin_width
        self.w_floor_margin = cfg.w_floor_margin


        # Molecules with few reference peaks are the hardest for a dense decoder: a
        # few spurious bins dominate the cosine. The true count is known at training
        # time, so sparsity is scaled up for small counts. Clamped >= 1.0, so it can
        # only add pressure.
        self.use_size_aware_sparsity = cfg.use_size_aware_sparsity
        self.size_aware_ref_count = cfg.size_aware_ref_count
        self.size_aware_max_mult = cfg.size_aware_max_mult

        # Penalises the soft count of active bins only where it exceeds the reference
        # count by more than count_calib_slack, so it cannot punish under-prediction.
        self.use_count_calibration = cfg.use_count_calibration
        self.w_count_calib = cfg.w_count_calib
        self.count_calib_slack = cfg.count_calib_slack
        self.count_calib_threshold = cfg.count_calib_threshold

        # One global slack caps recall hardest on highly fragmented spectra. The
        # effective slack therefore scales with the molecule's reference peak count,
        # clamped both ways.
        self.use_adaptive_count_calib_slack = cfg.use_adaptive_count_calib_slack
        self.adaptive_slack_ref_count = cfg.adaptive_slack_ref_count
        self.adaptive_slack_min_mult = cfg.adaptive_slack_min_mult
        self.adaptive_slack_max_mult = cfg.adaptive_slack_max_mult
        # sharpness=50 was verified too smooth: background intensity ~0.01-0.02 gives
        # ~0.12 per bin, contributing ~60 phantom soft-count over ~500 bins regardless
        # of how many bins are truly active. 300 recovers the true count to ~0.2.
        self.count_calib_sharpness = cfg.count_calib_sharpness

        # The magnitude, KL, Wasserstein and sparsity terms are proxies for spectral
        # cosine. This adds the cosine itself, alongside them rather than in place.
        self.use_direct_cosine_loss = cfg.use_direct_cosine_loss
        self.w_direct_cosine = cfg.w_direct_cosine


        # Peaks such as M-15, M-18 and M-28 share a NEUTRAL-LOSS offset, not an
        # absolute mass, so a decoder indexed in absolute m/z learns each one
        # separately. This second head's bin k means "a loss of k Da"; it is gathered
        # to (molwt_bin - j) and blended with the forward head at the logit level, so
        # the gated decomposition downstream is unchanged.
        self.use_reverse_mz_head = cfg.use_reverse_mz_head
        if self.use_reverse_mz_head:
            # Same shape/width as decoder_I_dense and decoder_gate so the
            # reverse path has exactly the forward path's capacity.
            self.decoder_I_reverse = nn.Sequential(
                nn.Linear(latent_dim, latent_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(latent_dim // 2, 1)
            )
            self.decoder_reverse_gate = nn.Sequential(
                nn.Linear(latent_dim, latent_dim // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(latent_dim // 2, 1)
            )
            # Bias the blend toward the forward head (sigmoid(2.0)=0.88) so the reverse
            # path has to earn its way in rather than starting at an untrained 50/50.
            nn.init.constant_(self.decoder_reverse_gate[-1].bias,
                              cfg.reverse_gate_bias_init)
            # Neutral-loss offset of output bin j for molecular weight in bin m: (m - j).
            self.register_buffer(
                "_rev_bin_arange",
                torch.arange(self.n_bins, dtype=torch.long),
                persistent=False,
            )

        # I -> I**p on prediction and target inside the loss only, reweighting the
        # shape gradient toward non-base peaks. The output space stays raw, so no
        # inverse transform is needed and p=1.0 is the uncompressed behaviour. The
        # clamp is required: d/dx x**p is unbounded at 0 for p < 1.
        self.intensity_loss_power = cfg.intensity_loss_power

        # Cosine-family objectives barely move when the two strongest peaks swap,
        # which is exactly what a library search is most sensitive to. A margin
        # ranking loss over ordered pairs among the reference top-K penalises that.
        self.use_pairwise_rank_loss = cfg.use_pairwise_rank_loss
        self.w_pairwise_rank = cfg.w_pairwise_rank
        self.pairwise_rank_k = cfg.pairwise_rank_k
        self.pairwise_rank_margin = cfg.pairwise_rank_margin





        # With probability cond_dropout_p a step uses a null condition, so the model
        # also learns the unconditional distribution; at inference the two can be
        # extrapolated apart by guidance_scale (1.0 = plain conditional).
        self.use_cond_dropout = cfg.use_cond_dropout
        self.cond_dropout_p = cfg.cond_dropout_p

        self.num_timesteps = 100
        self.betas = None
        self.alphas = None
        self.alpha_cumprod = None
        self.multi_step_training = multi_step_training
        self.num_steps = num_steps
        self.normalize_pred_intensity = normalize_pred_intensity

        # ---------- DEBUG ----------
        self.enable_debug_pairs = False
        self.debug_dir = "./debug_pairs"
        self.debug_topk = 10
        self.debug_max_samples_per_epoch = 32
        self._debug_logged_smiles = set()
        self.sample_metadata = {}

    # ---------- basic knobs ----------
    def set_epoch_info(self, current_epoch, total_epochs):
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs

    def sigmoid_annealing_weight(self, epoch=None, total_epochs=None, a=None, e0=None):
        """ sigma(x) = 1 / (1 + exp(-a * (x - e0))), x = epoch / total_epochs
        in [0, 1). At x=e0, sigma=0.5 (the transition midpoint); for the
        default e0=0.5, sigma(epoch=0) approx 0.0067, i.e. Wasserstein-
        dominant early and KL-dominant late. An un-offset sigmoid(a*x)
        would instead start at 0.5 for any a. """
        epoch = self.current_epoch if epoch is None else epoch
        total_epochs = self.total_epochs if total_epochs is None else total_epochs
        a = self.schedule_a if a is None else a
        e0 = self.schedule_e0 if e0 is None else e0
        if not total_epochs or total_epochs <= 0:
            return 0.5
        x = epoch / total_epochs
        return 1.0 / (1.0 + math.exp(-a * (x - e0)))

    def set_debug(self, enable=True, out_dir="./debug_pairs", topk=10, max_samples=32):
        self.enable_debug_pairs = enable
        self.debug_dir = out_dir
        self.debug_topk = topk
        self.debug_max_samples_per_epoch = max_samples
        os.makedirs(self.debug_dir, exist_ok=True)

    # ---------- training-time knobs ----------
    def get_adaptive_beta_schedule(self, complexity_score, schedule_type='cosine'):
        steps = torch.linspace(0, 1, self.num_timesteps+1, device=self.device)
        alphas = torch.cos((steps + 0.008) / 1.008 * math.pi / 2)**2
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = torch.clamp(betas, 0.0001, 0.999)
        scaling = 0.3 + complexity_score * 0.5
        betas = betas * scaling
        return betas

    def get_beta_schedule(self, schedule_type='cosine'):
        steps = torch.linspace(0, 1, self.num_timesteps+1, device=self.device)
        if schedule_type == 'cosine':
            alphas = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = torch.clamp(betas, 0.0001, 0.999)
        else:
            raise ValueError(f"Unknown schedule_type: {schedule_type}")
        return betas

    def get_noise_alpha(self, power=2.0, min_alpha=0.01, fast_decay_point=0.9):
        if self.total_epochs == 0:
            return 1.0
        progress = self.current_epoch / self.total_epochs
        if progress >= fast_decay_point:
            alpha = min_alpha
        else:
            alpha = (1.0 - progress) ** power
            alpha = max(min_alpha, alpha)
        return alpha

    # ---------- diffusion core ----------
    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            alpha = self.get_noise_alpha()
            noise = custom_noise_like(x_0, mode=self.noise_mode, alpha=alpha)
        alpha_cumprod_t = self.alpha_cumprod[t].view(-1, 1, 1)
        return torch.sqrt(alpha_cumprod_t) * x_0 + torch.sqrt(1 - alpha_cumprod_t) * noise, noise

    def p_sample(self, x_t, t, dependency):
        dependency = align_tensor(dependency, x_t)
        predicted_noise = self.reverse_diffusion(x_t, dependency, t=t)

        beta_t = self.betas[t].view(-1, 1, 1)
        alpha_t = self.alphas[t].view(-1, 1, 1)
        alpha_cumprod_t = self.alpha_cumprod[t].view(-1, 1, 1)

        def safe_sqrt(x, eps=1e-12):
            return torch.sqrt(torch.clamp(x, min=eps))

        mu = (1.0 / safe_sqrt(alpha_t)) * (x_t - (1 - alpha_t) / safe_sqrt(1 - alpha_cumprod_t) * predicted_noise)

        if t[0] > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(beta_t)
            x_t_minus_1 = mu + sigma * noise
        else:
            x_t_minus_1 = mu

        return x_t_minus_1, predicted_noise

    # ---------- forward ----------
    def _pool_molecule(self, z_per_atom):
        """ Attention-pool per-atom embeddings into one per-molecule vector.
        z_per_atom: (N_atoms, D) or (B, N_atoms, D) -> (D,) or (B, D).
        Mirrors model/gnn.py's own (unused, wrong-width-for-this-stage)
        pool_global formula, reimplemented here at latent_dim width. """
        pool_w = F.softmax(self.mol_pool_attn(z_per_atom).squeeze(-1), dim=-1)  # (N_atoms,) or (B, N_atoms)
        return (z_per_atom * pool_w.unsqueeze(-1)).sum(dim=-2)                  # (D,) or (B, D)

    def _parabolic_mz(self, I_dense, mz_grid):
        """ Deterministic parabolic (quadratic) peak-refinement, factored out
        of forward() so predict_topk_peaks' CFG blend (see below) can
        recompute it from a post-blend I_dense instead of reusing the
        conditional pass's mz (which would silently ignore whatever the
        blend did to peak shape/position). Bounded to +-0.5 Da - see
        mz_residual_max in __init__. """
        I_left = torch.cat([I_dense[..., :1], I_dense[..., :-1]], dim=-1)
        I_right = torch.cat([I_dense[..., 1:], I_dense[..., -1:]], dim=-1)
        denom = I_left - 2.0 * I_dense + I_right
        is_local_max = (I_dense > I_left) & (I_dense > I_right)
        safe_denom = torch.where(denom.abs() < 1e-4, -1e-4 * torch.ones_like(denom), denom)
        raw_offset = 0.5 * (I_left - I_right) / safe_denom
        mz_residual = torch.where(is_local_max, raw_offset, torch.zeros_like(raw_offset))
        mz_residual = mz_residual.clamp(-self.mz_residual_max, self.mz_residual_max)
        return mz_grid + mz_residual

    def _seed_bins(self, mol_summary):
        """ mol_summary: (D,) or (B, D) -> (n_bins, D) or (B, n_bins, D):
        the per-molecule summary broadcast to every fixed m/z bin, offset by
        that bin's own identity embedding so the (permutation-invariant)
        reverse-diffusion Transformer has positional information to work
        with. """
        bin_ids = torch.arange(self.n_bins, device=mol_summary.device)
        return mol_summary.unsqueeze(-2) + self.bin_embed(bin_ids)

    def forward(self, fingerprints, adjacencies, molecular_sizes, dependency, feature_tensor, t,
                force_null_condition=False):
        if self.betas is None:
            complexity_score = compute_complexity(molecular_sizes, adjacencies, dependency)
            avg_complexity = complexity_score.mean().item()
            self.betas = self.get_adaptive_beta_schedule(avg_complexity)
            self.alphas = 1.0 - self.betas
            self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)

        # --- GNN + feature embedding ---
        mol_vec = self.encoder(fingerprints, adjacencies, molecular_sizes, dependency, feature_tensor)
        feature_emb = self.feature_fc(feature_tensor)
        feature_emb = align_tensor(feature_emb, mol_vec)
        mol_vec = torch.cat([mol_vec, feature_emb], dim=-1)
        z_per_atom = self.linear_proj(mol_vec)     # (N_atoms, latent_dim) or (B, N_atoms, latent_dim)

        mol_summary = self._pool_molecule(z_per_atom)  # (latent_dim,) or (B, latent_dim)

        # ----- conditioning dropout / forced-null override -----
        is_null_condition = force_null_condition or (
            self.training and self.use_cond_dropout and torch.rand(()).item() < self.cond_dropout_p
        )
        if is_null_condition:
            mol_summary = torch.zeros_like(mol_summary)

        z = self._seed_bins(mol_summary)                # (n_bins, latent_dim) or (B, n_bins, latent_dim)
        if z.dim() == 2:
            # Keep a 3D (1, n_bins, D) shape even unbatched, rather than letting
            # alpha_cumprod[t].view(-1,1,1) broadcast-promote a 2D z partway through.
            z = z.unsqueeze(0)

        x_t, noise = self.q_sample(z, t)
        predicted_mz_list = []
        predicted_intensity_list = []
        predicted_intensity_logit_list = []
        predicted_gate_logit_list = []
        predicted_noise_list = []
        x_t_list = []
        x_t_minus_1_list = []

        mz_grid = self.mz_grid_tensor
        if z.dim() == 3:
            mz_grid = mz_grid.unsqueeze(0).expand(z.size(0), -1)

        # FFN-one-pass runs exactly once regardless of NUM_STEPS - there is
        # no t-indexed trajectory to iterate over.
        num_effective_steps = self.num_steps if self.multi_step_training else 1
        for step in range(num_effective_steps):
            current_t = torch.clamp(t - step, min=0)
            # Condition each refinement step on mol_summary, not `dependency` (real at
            # train time, zero at test). Otherwise molecule identity enters only once,
            # before noise, and the denoise cycle dilutes it onto one fixed bin.
            x_t_minus_1, predicted_noise = self.p_sample(x_t, current_t, mol_summary)

            x_dep = self.molecule_film(x_t_minus_1, mol_summary)  # (..., n_bins, C)

            # Independent per-bin regression; bin_baseline carries the corpus-wide prior,
            # so the decoder only represents this molecule's deviation from it.
            I_deviation = self.decoder_I_dense(x_dep).squeeze(-1)  # (..., n_bins)
            I_logit = self.bin_baseline + I_deviation

            # Bin k of the reverse head means "a neutral loss of k Da", so absolute output
            # bin j is served by its entry at (molwt_bin - j).
            if self.use_reverse_mz_head:
                I_rev_nl = self.decoder_I_reverse(x_dep).squeeze(-1)   # (..., n_bins), neutral-loss coords
                rev_gate = torch.sigmoid(self.decoder_reverse_gate(x_dep).squeeze(-1))
                mol_weight_rev = feature_tensor[..., 2]                 # raw Daltons
                molwt_bin = torch.round(
                    (mol_weight_rev - MZ_MIN) / BIN_WIDTH
                ).long().clamp(0, self.n_bins - 1).reshape(-1)          # (1,) or (B,)
                # Gather on a guaranteed-2D view so it is correct for both call shapes, then
                # restore the caller's rank.
                _sq = (I_logit.dim() == 1)
                _fwd = I_logit.unsqueeze(0) if _sq else I_logit
                _rev = I_rev_nl.unsqueeze(0) if _sq else I_rev_nl
                _g = rev_gate.unsqueeze(0) if _sq else rev_gate
                if molwt_bin.numel() == 1 and _fwd.size(0) > 1:
                    molwt_bin = molwt_bin.expand(_fwd.size(0))
                # (molwt_bin - j) mod n_bins: output bin j reads the reverse
                # head at a neutral loss of (MolWt - m/z_j) Da.
                idx = (molwt_bin.unsqueeze(1) - self._rev_bin_arange.unsqueeze(0)) % self.n_bins
                _rev_abs = torch.gather(_rev, -1, idx.expand(_rev.size(0), self.n_bins))
                # Blended at the logit level, before the softplus.
                _blended = _g * _fwd + (1.0 - _g) * _rev_abs
                I_logit = _blended.squeeze(0) if _sq else _blended
            if self.use_gated_intensity_decoder:
                gate_logit = self.decoder_gate(x_dep).squeeze(-1)
                I_dense = torch.sigmoid(gate_logit) * F.softplus(I_logit)
            else:
                gate_logit = None
                I_dense = F.softplus(I_logit)
            predicted_gate_logit_list.append(gate_logit)

            # Parabolic vertex offset at each local maximum (see __init__), bounded to
            # +/-0.5 Da so the evaluation binning is unaffected.
            mz_pred = self._parabolic_mz(I_dense, mz_grid)

            predicted_mz_list.append(mz_pred)
            predicted_intensity_list.append(I_dense)
            predicted_intensity_logit_list.append(I_logit)
            predicted_noise_list.append(predicted_noise)
            x_t_list.append(x_t)
            x_t_minus_1_list.append(x_t_minus_1)

            x_t = x_t_minus_1

        return (
            predicted_mz_list, predicted_intensity_list, noise, predicted_noise_list,
            x_t_list, x_t_minus_1_list, z, predicted_intensity_logit_list,
            predicted_gate_logit_list,
        )

    @staticmethod
    def normalize_by_top1(x, eps=1e-8):
        """
        Normalize each row by its max (top-1) so that max becomes 1.0.
        Input: (B, N)
        """
        maxv, _ = torch.max(x, dim=1, keepdim=True)
        return x / (maxv + eps), maxv

    # ---------- regularizers ----------
    def intensity_upper_bound_penalty(self, predicted_intensity, max_val=1.2, weight=1.0):
        excess = F.relu(predicted_intensity - max_val)
        return weight * torch.mean(excess ** 2)

    # ---------- DEBUG writer ----------
    def _debug_write_pairs(self, epoch, smiles, tgt_mz, tgt_I, pred_mz, pred_I, T=None):
        if smiles in self._debug_logged_smiles:
            return
        if len(self._debug_logged_smiles) >= self.debug_max_samples_per_epoch:
            return

        os.makedirs(self.debug_dir, exist_ok=True)
        out_path = os.path.join(self.debug_dir, f"pairs_epoch{epoch}.csv")
        write_header = not os.path.exists(out_path)

        tgt_mz_np = tgt_mz.detach().cpu().float().numpy().reshape(-1)
        tgt_I_np  = tgt_I.detach().cpu().float().numpy().reshape(-1)
        pred_mz_np = pred_mz.detach().cpu().float().numpy().reshape(-1)
        pred_I_np  = pred_I.detach().cpu().float().numpy().reshape(-1)

        order_t = tgt_I_np.argsort()[::-1]
        tgt_mz_np = tgt_mz_np[order_t]
        tgt_I_np  = tgt_I_np[order_t]

        order_p = pred_I_np.argsort()[::-1]
        pred_mz_np = pred_mz_np[order_p]
        pred_I_np  = pred_I_np[order_p]

        def entropy(p):
            p = p.clip(1e-8, None)
            p = p / p.sum()
            return float(-(p * np.log(p)).sum())

        tgt_ent = entropy(tgt_I_np.copy())
        pred_ent = entropy(pred_I_np.copy())
        pred_I_std = float(np.std(pred_I_np))
        pred_mz_min_gap = float(np.min(np.diff(np.sort(pred_mz_np))) if len(pred_mz_np) > 1 else 0.0)
        tgt_unique_mz = int(len(np.unique(np.round(tgt_mz_np, 3))))

        matched = []
        if T is not None:
            T_b = T[0].detach().cpu().numpy() if T.dim() == 3 else T.detach().cpu().numpy()
            match_idx = T_b.argmax(axis=1).tolist()
            matched = [int(m) for m in match_idx]

        with open(out_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow([
                    "epoch","smiles","num_tgt_peaks","num_pred_peaks",
                    "tgt_entropy","pred_entropy","pred_I_std","pred_mz_min_gap","tgt_unique_mz",
                    "tgt_mz_sorted_desc","tgt_I_sorted_desc","pred_mz_sorted_desc","pred_I_sorted_desc","OT_match_pred_to_tgt_idx"
                ])
            w.writerow([
                epoch, smiles, len(tgt_mz_np), len(pred_mz_np),
                f"{tgt_ent:.4f}", f"{pred_ent:.4f}", f"{pred_I_std:.4f}", f"{pred_mz_min_gap:.4f}", tgt_unique_mz,
                ";".join([f"{x:.3f}" for x in tgt_mz_np[:self.debug_topk]]),
                ";".join([f"{x:.3f}" for x in tgt_I_np[:self.debug_topk]]),
                ";".join([f"{x:.3f}" for x in pred_mz_np[:self.debug_topk]]),
                ";".join([f"{x:.3f}" for x in pred_I_np[:self.debug_topk]]),
                ";".join([str(x) for x in matched[:self.debug_topk]]) if matched else ""
            ])

        self._debug_logged_smiles.add(smiles)

    # ---------- main loss ----------
    def loss_fn(
        self,
        predicted_mz_list,
        predicted_intensity_list,
        target_dense,
        z_0,
        x_t_list,
        x_t_minus_1_list,
        noise,
        predicted_noise_list,
        t,
        dependency,
        predicted_intensity_logit_list,
        predicted_gate_logit_list=None,
        novelty_factor=1.0,
    ):
        """
        Dense full-spectrum loss: predicted_intensity_list[step] and
        target_dense are both (n_bins,) or (B, n_bins) on the identical
        fixed m/z grid (see forward()/__init__ n_bins), so no
        matching/assignment problem exists between prediction and target -
        magnitude (Huber) + KL + an exact closed-form 1D Wasserstein-1 are
        computed directly, bin-for-bin.
        """
        mse_loss = nn.MSELoss()
        huber_loss = nn.HuberLoss(delta=1.0)

        total_loss = 0
        total_mag_loss = 0
        total_kl_loss = 0
        total_noise_pred_loss = 0
        total_recon_loss = 0
        total_l2_reg = 0
        total_kl_component = 0.0
        total_wass_component = 0.0
        total_top1_ce_loss = 0.0

        num_steps = len(predicted_intensity_list)

        for step in range(num_steps):
            pred_mz = predicted_mz_list[step]               # (n_bins,) or (B, n_bins) = mz_grid + residual
            pred_I = predicted_intensity_list[step]        # (n_bins,) or (B, n_bins)
            pred_I_logit = predicted_intensity_logit_list[step]  # (n_bins,) or (B, n_bins), pre-softplus
            pred_gate_logit = predicted_gate_logit_list[step] if predicted_gate_logit_list is not None else None
            predicted_noise = predicted_noise_list[step]
            x_t = x_t_list[step]
            x_t_minus_1 = x_t_minus_1_list[step]

            if pred_I.dim() == 1: pred_I = pred_I.unsqueeze(0)
            if pred_I_logit.dim() == 1: pred_I_logit = pred_I_logit.unsqueeze(0)
            if pred_gate_logit is not None and pred_gate_logit.dim() == 1:
                pred_gate_logit = pred_gate_logit.unsqueeze(0)
            tgt_I = target_dense
            if tgt_I.dim() == 1: tgt_I = tgt_I.unsqueeze(0)
            tgt_I = _expand_batch_to(tgt_I, pred_I.size(0))

            # ----- compressed views for the shape terms -----
            if self.intensity_loss_power != 1.0:
                _p = self.intensity_loss_power
                pred_I_c = pred_I.clamp_min(1e-8).pow(_p)
                tgt_I_c = tgt_I.clamp_min(1e-8).pow(_p)
                # A zero target bin must stay exactly zero; otherwise every empty bin gains a
                # constant (1e-8)**p floor and the target is no longer sparse.
                tgt_I_c = torch.where(tgt_I > 0, tgt_I_c, torch.zeros_like(tgt_I_c))
                pred_I_c = torch.where(pred_I > 0, pred_I_c, torch.zeros_like(pred_I_c))
            else:
                pred_I_c, tgt_I_c = pred_I, tgt_I

            mag_loss = huber_loss(pred_I_c, tgt_I_c)
            total_mag_loss += mag_loss

            # ----- margin around the peak-existence threshold -----
            floor_margin_loss = pred_I.new_zeros(())
            if self.use_floor_margin_loss:
                floor = self.floor_margin_frac * pred_I.max(dim=-1, keepdim=True).values  # (B, 1), broadcasts against (B, n_bins) below
                true_mask_fm = (tgt_I > 0).float()
                false_mask_fm = 1.0 - true_mask_fm
                true_gap = F.relu(floor + self.floor_margin_width - pred_I)
                false_gap = F.relu(pred_I - (floor - self.floor_margin_width))
                true_denom = true_mask_fm.sum(dim=-1).clamp_min(1.0)
                false_denom = false_mask_fm.sum(dim=-1).clamp_min(1.0)
                true_side = ((true_gap * true_mask_fm).sum(dim=-1) / true_denom).mean()
                false_side = ((false_gap * false_mask_fm).sum(dim=-1) / false_denom).mean()
                floor_margin_loss = true_side + false_side

            # A sharp categorical signal on which bin is the true dominant peak. The
            # per-bin losses average disagreement over all bins instead of concentrating
            # on the one decision that was observed to collapse.
            top1_true_idx = tgt_I.argmax(dim=-1)
            top1_ce_loss = F.cross_entropy(pred_I_logit, top1_true_idx)
            total_top1_ce_loss += top1_ce_loss

            # A blanket L1 shrinks the whole spectrum proportionally. The target is known
            # at training time, so the penalty applies only where it says the bin is
            # empty, leaving magnitude and KL to drive the bins that carry a peak.
            zero_mask = (tgt_I <= 0).float()
            sparsity_loss = (pred_I * zero_mask).sum(dim=-1).mean() / zero_mask.sum(dim=-1).clamp_min(1.0).mean()

            # ----- sparsity weight -----
            effective_w_sparsity = self.w_sparsity
            # ----- size-aware sparsity multiplier -----
            if self.use_size_aware_sparsity:
                true_count_mean = (tgt_I > 0).float().sum(dim=-1).mean().clamp_min(1.0)
                size_mult = (self.size_aware_ref_count / true_count_mean).clamp(min=1.0, max=self.size_aware_max_mult)
                effective_w_sparsity = effective_w_sparsity * size_mult

            # ----- count calibration -----
            count_calib_loss = pred_I.new_zeros(())
            if self.use_count_calibration:
                true_count = (tgt_I > 0).float().sum(dim=-1)
                soft_count = torch.sigmoid(
                    (pred_I - self.count_calib_threshold) * self.count_calib_sharpness
                ).sum(dim=-1)
                effective_slack = self.count_calib_slack
                if self.use_adaptive_count_calib_slack:
                    # < 1 tightens the limit for simple molecules, > 1 loosens it for complex ones;
                    # clamped both ways so it can only rescale the base slack.
                    slack_mult = (true_count / self.adaptive_slack_ref_count).clamp(
                        min=self.adaptive_slack_min_mult, max=self.adaptive_slack_max_mult
                    )
                    effective_slack = self.count_calib_slack * slack_mult
                excess = F.relu(soft_count - true_count * effective_slack)
                count_calib_loss = (excess ** 2).mean()


            # ----- direct full-spectrum cosine -----
            direct_cosine_loss = pred_I.new_zeros(())
            if self.use_direct_cosine_loss:
                direct_cosine_loss = 1.0 - F.cosine_similarity(pred_I_c, tgt_I_c, dim=-1, eps=1e-8).mean()

            # ----- pairwise ranking over the reference top-K -----
            pairwise_rank_loss = pred_I.new_zeros(())
            if self.use_pairwise_rank_loss:
                kr = min(self.pairwise_rank_k, tgt_I.size(-1))
                tgt_kr, idx_kr = tgt_I.topk(kr, dim=-1)
                pred_kr = pred_I.gather(-1, idx_kr)                    # (B, kr)
                t_i = tgt_kr.unsqueeze(-1)                             # (B, kr, 1)
                t_j = tgt_kr.unsqueeze(-2)                             # (B, 1, kr)
                p_i = pred_kr.unsqueeze(-1)
                p_j = pred_kr.unsqueeze(-2)
                pair_mask = ((t_i > t_j) & (t_j > 0)).to(pred_kr.dtype)
                hinge = F.relu(self.pairwise_rank_margin - (p_i - p_j)) * pair_mask
                denom_pairs = pair_mask.sum(dim=(-1, -2)).clamp_min(1.0)
                pairwise_rank_loss = (hinge.sum(dim=(-1, -2)) / denom_pairs).mean()



            # ----- distributions on the shared, ordered m/z axis -----
            eps = 1e-8
            p = tgt_I / (tgt_I.sum(dim=-1, keepdim=True) + eps)
            q = pred_I / (pred_I.sum(dim=-1, keepdim=True) + eps)

            kl_loss = torch.sum(p * torch.log((p + eps) / (q + eps)), dim=-1).mean()
            total_kl_loss += kl_loss

            # Exact closed-form 1D Wasserstein-1: p and q share one fixed ordered support,
            # so W1 is the integral of |CDF_p - CDF_q| and needs no Sinkhorn approximation.
            cdf_p = torch.cumsum(p, dim=-1)
            cdf_q = torch.cumsum(q, dim=-1)
            wass_comp = ((cdf_p - cdf_q).abs().sum(dim=-1) * BIN_WIDTH).mean()

            ub_penalty = self.intensity_upper_bound_penalty(pred_I, max_val=1.2, weight=1.0)

            # Generic diffusion terms, unrelated to the spectrum representation.
            noise_pred_loss = 1e-1 * mse_loss(predicted_noise, noise)
            recon_loss = mse_loss(x_t_minus_1.mean(dim=-1), z_0.mean(dim=-1))
            l2_reg = 1e-5 * sum(torch.norm(param, 2) for param in self.parameters())
            total_noise_pred_loss += noise_pred_loss
            total_recon_loss += recon_loss
            total_l2_reg += l2_reg

            total_kl_component += kl_loss
            total_wass_component += wass_comp

            total_loss += (
                mag_loss + kl_loss + ub_penalty + noise_pred_loss + recon_loss + l2_reg
                + effective_w_sparsity * sparsity_loss
                + self.w_top1_ce * top1_ce_loss
            )
            if self.use_count_calibration:
                total_loss = total_loss + self.w_count_calib * count_calib_loss
            if self.use_direct_cosine_loss:
                total_loss = total_loss + self.w_direct_cosine * direct_cosine_loss
            if self.use_pairwise_rank_loss:
                total_loss = total_loss + self.w_pairwise_rank * pairwise_rank_loss
            if self.use_floor_margin_loss:
                total_loss = total_loss + self.w_floor_margin * floor_margin_loss
            # The annealing weight is applied to an exact pairing on the shared m/z axis;
            # loss_mode selects the weighting variant.
            if self.use_dynamic_schedule:
                sig = self.sigmoid_annealing_weight()
                if self.loss_mode == "wass_to_kl":
                    w_kl, w_wass = sig, (1.0 - sig)
                elif self.loss_mode == "kl_to_wass":
                    w_kl, w_wass = (1.0 - sig), sig
                elif self.loss_mode == "only_kl":
                    w_kl, w_wass = 1.0, 0.0
                elif self.loss_mode == "only_wass":
                    w_kl, w_wass = 0.0, 1.0
                elif self.loss_mode == "balanced":
                    w_kl, w_wass = 0.5, 0.5
                else:
                    w_kl, w_wass = sig, (1.0 - sig)  # unrecognized loss_mode -> proposed schedule (old default)
                dynamic_term = w_kl * kl_loss + w_wass * wass_comp
                total_loss = total_loss + self.dynamic_schedule_weight * dynamic_term

            # DEBUG writer
            if self.enable_debug_pairs:
                max_b = min(pred_I.size(0), self.debug_max_samples_per_epoch)
                for b in range(max_b):
                    smiles = f"idx_{b}"
                    if isinstance(self.sample_metadata, dict):
                        meta = self.sample_metadata.get(b, None)
                        if isinstance(meta, dict) and "smiles" in meta:
                            smiles = meta["smiles"]
                    if smiles in self._debug_logged_smiles:
                        continue
                    self._debug_write_pairs(
                        epoch=self.current_epoch,
                        smiles=smiles,
                        tgt_mz=self.mz_grid_tensor,
                        tgt_I=tgt_I[b],
                        pred_mz=pred_mz[b],
                        pred_I=pred_I[b],
                        T=None
                    )

        num_steps = max(1, num_steps)
        return (
            total_loss / num_steps,
            total_mag_loss / num_steps,
            total_kl_loss / num_steps,
            total_noise_pred_loss / num_steps,
            total_recon_loss / num_steps,
            total_l2_reg / num_steps,
            total_kl_component / num_steps,
            total_wass_component / num_steps,
            total_top1_ce_loss / num_steps,
        )

    # ---------- inference ----------
    @torch.no_grad()
    def predict_topk_peaks(
        self,
        fingerprints,
        adjacencies,
        molecular_sizes,
        dependency,
        feature_tensor,
        steps=None,
        k=3,
        t=None,
        normalize_intensity=True,
        temperature: float = 1.2,
        guidance_scale: float = None,
        n_samples: int = None,
    ):
        if steps is None:
            steps = self.num_timesteps - 1
        if t is None:
            # One unbatched molecule per call (see forward()) - fingerprints
            # is a 1D (N_atoms,) node-index tensor, not a batch axis.
            t = torch.full((1,), steps, dtype=torch.long, device=self.device)
        if guidance_scale is None:
            guidance_scale = 1.0
        if n_samples is None:
            n_samples = 1

        def _sample_once():
            """ One full reverse-diffusion draw (mz, intensity) as it exists
            today (steps loop -> optional CFG blend). Every call re-draws
            p_sample's stochastic noise (see forward()'s q_sample/p_sample),
            so repeated calls on the SAME molecule are genuinely
            independent samples from this model's output distribution, not
            duplicates - the premise the ensemble averaging below relies on. """
            out = self.forward(fingerprints, adjacencies, molecular_sizes, dependency, feature_tensor, t)
            s_mz = out[0][-1]
            s_intensity = out[1][-1]
            if guidance_scale != 1.0:
                # ----- classifier-free guidance -----
                out_uncond = self.forward(fingerprints, adjacencies, molecular_sizes, dependency, feature_tensor, t,
                                           force_null_condition=True)
                logit_cond = out[7][-1]
                logit_uncond = out_uncond[7][-1]
                guided_logit = logit_uncond + guidance_scale * (logit_cond - logit_uncond)
                s_intensity = F.softplus(guided_logit)
                mz_grid = self.mz_grid_tensor.unsqueeze(0).expand(s_intensity.size(0), -1)
                s_mz = self._parabolic_mz(s_intensity, mz_grid)
            return s_mz, s_intensity

        pred_mz, pred_intensity = _sample_once()

        if n_samples > 1:
            # Reverse diffusion draws fresh noise at every t > 0, so one sample carries
            # sampling variance. m/z is re-derived from the AVERAGED curve, not averaged
            # across each draw's refined positions, since local maxima shift between draws.
            intensity_sum = pred_intensity
            for _ in range(n_samples - 1):
                _, s_intensity = _sample_once()
                intensity_sum = intensity_sum + s_intensity
            pred_intensity = intensity_sum / n_samples
            mz_grid = self.mz_grid_tensor.unsqueeze(0).expand(pred_intensity.size(0), -1)
            pred_mz = self._parabolic_mz(pred_intensity, mz_grid)

        # Scale to unit mean, apply the sampling temperature, and clamp
        # away any negative values the averaging may have introduced.
        pred_intensity = pred_intensity / (pred_intensity.abs().mean(dim=1, keepdim=True) + 1e-8)
        pred_intensity = pred_intensity / temperature
        pred_intensity = pred_intensity.clamp_min(0.0)

        topk_mz, topk_int = select_top_k(pred_mz, pred_intensity, k=k)

        if normalize_intensity or self.normalize_pred_intensity:
            topk_int, _ = self.normalize_by_top1(topk_int)

        return topk_mz, topk_int

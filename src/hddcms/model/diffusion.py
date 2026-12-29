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


# --------------------------
# Utility functions
# --------------------------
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
    # Defensive: indices come from `intensity`'s own index space. If a
    # caller ever passes an `mz` that's shorter than `intensity`, clamping
    # here trades an IndexError crash for merely-wrong-but-finite values,
    # which won't take down an hours-long training run.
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


# --------------------------
# Model
# --------------------------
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

        # ===== Dynamic Wasserstein <-> KL annealing schedule =====
        # w(e) = sigmoid(a * (e/E - e0)) interpolates the shape term from a
        # Wasserstein-1 distance (early, position-aware) to a KL divergence
        # (late, magnitude-aware). e0 offsets the transition so training
        # genuinely starts Wasserstein-dominated; an un-offset sigmoid(a*e/E)
        # would start at 0.5 for any a. When disabled the weight is computed
        # but not applied, which gives a clean on/off ablation.
        self.use_dynamic_schedule = use_dynamic_schedule
        self.schedule_a = schedule_a
        self.schedule_e0 = schedule_e0
        self.dynamic_schedule_weight = dynamic_schedule_weight

        # ===== Encoders =====
        # feature_dim is threaded explicitly into the encoder: it keeps its
        # own descriptor projection, which must match the width of the
        # descriptor vector the preprocessing stage emits.
        self.encoder = GraphNeuralNetwork(N_fingerprints, dim, num_layers, num_layers, device, feature_dim=feature_dim)
        self.feature_fc = nn.Linear(feature_dim, 50)
        self.linear_proj = nn.Linear(dim + 50, latent_dim)
        self.reverse_diffusion = ReverseDiffusionUNet(latent_dim=latent_dim, target_dim=latent_dim)

        # Conditions the denoised latent on molecule identity (the pooled
        # mol_summary) immediately before the intensity decode, rather than
        # on the raw dependency tensor, which is zeroed at inference time.
        self.molecule_film = FiLM(latent_dim, in_channels=latent_dim)

        self.noise_mode = noise_mode
        self.loss_mode = loss_mode
        self.mz_min = mz_min
        self.mz_max = mz_max

        # ===== Dense full-spectrum representation =====
        # The spectrum is represented as a fixed set of n_bins tokens, one
        # per nominal-mass bin on the same grid the evaluation metrics score
        # against (MZ_MIN..MZ_MAX at BIN_WIDTH Da). Each bin predicts only an
        # intensity at its own known m/z, so prediction and reference are
        # always index-aligned and no prediction-to-reference assignment
        # problem arises. self.mz_min/self.mz_max are a separate clamp on raw
        # model output at inference and do not size the decoder.
        self.n_bins = int(round((MZ_MAX - MZ_MIN) / BIN_WIDTH)) + 1
        self.register_buffer("mz_grid_tensor", MZ_MIN + BIN_WIDTH * torch.arange(self.n_bins, dtype=torch.float32))

        # Attention-pooling of the per-atom embeddings into a single
        # per-molecule summary vector, at latent_dim width (post-fusion).
        self.mol_pool_attn = nn.Linear(latent_dim, 1)
        # Per-bin identity embedding, seeded into z before diffusion starts
        # (see forward()), supplying the reverse-diffusion Transformer the
        # bin-order information a stock encoder stack has no other source of.
        self.bin_embed = nn.Embedding(self.n_bins, latent_dim)

        # ===== Dense intensity decoder =====
        # Independent per-bin regression (non-negative, unbounded above).
        # No cross-bin normalization, so sparsity is learned from the sparse
        # target itself (magnitude + KL/W1 terms in loss_fn) rather than
        # imposed by a competitive activation.
        self.decoder_I_dense = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, 1)
        )
        # Explicit corpus-wide "how commonly is this bin a peak" prior, kept
        # separate from the per-molecule decoder output. Without it the same
        # weights must encode both the generic EI fragment prior and the
        # molecule-specific deviation from it, which drives the prediction
        # toward a few generic low-mass bins irrespective of structure.
        self.bin_baseline = nn.Parameter(torch.zeros(self.n_bins))
        # Softplus is strictly positive everywhere, so without an explicit
        # sparsity pressure every bin retains some nonzero intensity. An L1
        # term on the raw non-negative intensity acts per-bin independently,
        # so it suppresses empty bins without introducing any cross-bin
        # competition.
        self.w_sparsity = cfg.w_sparsity

        # Precomputed once: full (n_bins, n_bins) bin-to-bin m/z distance
        # matrix, so the per-step loss below is a single masked-min
        # reduction instead of rebuilding it every call. mz_grid_tensor is
        # the same bin -> m/z mapping used by the evaluation metrics, so
        # "distance to nearest true peak" is consistent with that grid.
        self.register_buffer(
            "_bin_pairwise_dist",
            (self.mz_grid_tensor.unsqueeze(0) - self.mz_grid_tensor.unsqueeze(1)).abs(),
        )

        # ===== Hurdle-style existence gate =====
        # softplus(I_logit) is strictly positive everywhere, so peak
        # existence and peak magnitude are entangled in a single value. A
        # separate sigmoid existence-gate head factors them apart in the
        # standard hurdle / zero-inflated-regression form
        #     I_dense = gate * softplus(I_logit),
        # letting the gate drive genuinely empty bins to zero while the
        # magnitude head concentrates on the bins that do carry a fragment.
        # predicted_intensity_logit_list stays pre-gate, so the dominant-bin
        # classification term sees the ungated magnitude logits.
        self.use_gated_intensity_decoder = cfg.use_gated_intensity_decoder
        self.decoder_gate = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, 1)
        )
        # Positive gate bias (sigmoid(2.0) = 0.88) starts every bin mostly
        # open. A zero-init bias lets the gate slide into the degenerate
        # "close everything" solution, which is cheap under the sparse
        # target before the magnitude head has learned anything worth
        # opening for. Starting near-open means the model only has to learn
        # to close the specific bins that are actually empty. Configurable
        # so a gate-calibration study can compare this against a zero bias
        # or a train-prevalence logit without editing model code.
        gate_bias_init = cfg.gate_bias_init
        nn.init.constant_(self.decoder_gate[-1].bias, gate_bias_init)



        # ===== Real-valued m/z by parabolic peak interpolation =====
        # The dense-bin design would otherwise only ever emit exact integer grid
        # points. Rather than a learned residual head -- which has no sub-integer
        # ground truth to fit, this corpus's reference m/z values being exactly
        # integers -- m/z is refined by the standard spectroscopy/DSP method: at
        # each bin that is a local intensity maximum, fit a parabola through it
        # and its two neighbours' predicted intensities and take the vertex
        # offset. This needs no extra supervision, and is bounded to +/-0.5 Da
        # (half a bin) so a refined position can never cross into the adjacent
        # nominal-mass bin.
        self.mz_residual_max = 0.5

        self.w_top1_ce = cfg.w_top1_ce




        # ===== Adaptive margin around the peak-existence threshold =====
        # Peak precision/recall/F1 and the top-k metrics all rest on a hard
        # threshold: a bin counts as predicted iff its intensity exceeds
        # floor_margin_frac of the strongest predicted peak. The magnitude and
        # sparsity terms push intensities toward or away from their targets, but
        # none of them is aware of that particular boundary. This hinge term
        # places a margin around it directly: target-positive bins are pushed to
        # at least floor + margin, target-empty bins to at most floor - margin.
        self.use_floor_margin_loss = cfg.use_floor_margin_loss
        self.floor_margin_frac = cfg.floor_margin_frac
        self.floor_margin_width = cfg.floor_margin_width
        self.w_floor_margin = cfg.w_floor_margin


        # ===== Size-aware sparsity =====
        # Molecules with very few reference peaks (small or highly symmetric
        # species) are the hardest cases for a dense decoder: a handful of
        # spurious bins is enough to dominate the cosine. The reference peak
        # count is known exactly during training, so the sparsity weight is
        # scaled up when the current molecule's count is small. The multiplier
        # is clamped at >= 1.0, so it can only add pressure, never relax the
        # base weight for normally-sized spectra.
        self.use_size_aware_sparsity = cfg.use_size_aware_sparsity
        self.size_aware_ref_count = cfg.size_aware_ref_count
        self.size_aware_max_mult = cfg.size_aware_max_mult

        # ===== Count calibration =====
        # Penalises the differentiable (sigmoid-soft) count of active predicted
        # bins whenever it exceeds the reference peak count by more than
        # count_calib_slack. Only the excess direction is penalised, so the term
        # cannot work against recall by punishing under-prediction.
        # count_calib_threshold and count_calib_sharpness define "active" on the
        # same intensity scale the magnitude term trains against.
        self.use_count_calibration = cfg.use_count_calibration
        self.w_count_calib = cfg.w_count_calib
        self.count_calib_slack = cfg.count_calib_slack
        self.count_calib_threshold = cfg.count_calib_threshold

        # ===== Complexity-adaptive slack =====
        # A single global slack applies the same over-generation limit to every
        # molecule, which caps recall hardest on highly fragmented spectra -- the
        # regime where a dense decoder has the most to offer. The effective slack
        # is therefore made a function of the current molecule's reference peak
        # count: tighter than the base value for simple molecules, looser for
        # complex ones, clamped both ways so it can only rescale the base slack.
        self.use_adaptive_count_calib_slack = cfg.use_adaptive_count_calib_slack
        self.adaptive_slack_ref_count = cfg.adaptive_slack_ref_count
        self.adaptive_slack_min_mult = cfg.adaptive_slack_min_mult
        self.adaptive_slack_max_mult = cfg.adaptive_slack_max_mult
        # 50 (an earlier default) was verified too smooth: with the typical
        # background I_dense noise level (~0.01-0.02, well below threshold
        # but not zero), sigmoid((0.01-0.05)*50)~=0.12 per bin - summed over
        # ~500 mostly-background bins that alone contributes ~60 "phantom"
        # soft-count regardless of how many bins are genuinely active,
        # verified directly: sharpness=50 gave soft_count~63-65 for BOTH an
        # under-prediction (1 active bin) and a matched (3 active bins)
        # case, i.e. background noise dominated the signal entirely.
        # sharpness=300 was verified to recover the true active-bin count
        # almost exactly (within ~0.2) in the same synthetic check.
        self.count_calib_sharpness = cfg.count_calib_sharpness

        # ===== Direct full-spectrum cosine term =====
        # The magnitude, KL, Wasserstein and sparsity terms are all proxies that
        # correlate with spectral cosine similarity without targeting it. This
        # adds the cosine itself to the objective, alongside (not in place of)
        # those terms.
        self.use_direct_cosine_loss = cfg.use_direct_cosine_loss
        self.w_direct_cosine = cfg.w_direct_cosine


        # ===== Neutral-loss (reverse) prediction head =====
        # A decoder indexed only in absolute m/z has to learn each molecule's
        # high-mass fragments separately, even though peaks such as M-15, M-18
        # and M-28 sit at a shared NEUTRAL-LOSS offset rather than a shared
        # absolute mass. This adds a second per-bin head whose bin k means "a
        # neutral loss of k Da", gathered back into absolute coordinates at
        # (molwt_bin - j) and blended with the forward head by a learned per-bin
        # sigmoid gate. The blend happens at the logit level, before the softplus,
        # so the gated-intensity decomposition downstream is unchanged.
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
            # Bias the blend gate toward the FORWARD head at init
            # (sigmoid(2.0)=0.88), so the run starts as a small perturbation
            # of the verified P1 behaviour and has to earn its way onto the
            # reverse path, instead of starting at a 50/50 blend with an
            # untrained head - the same reasoning as decoder_gate's
            # forget-gate bias trick above.
            nn.init.constant_(self.decoder_reverse_gate[-1].bias,
                              cfg.reverse_gate_bias_init)
            # Neutral-loss offset of output bin j for a molecule whose
            # molecular weight falls in bin m: (m - j). Precomputed index
            # helper kept on-device alongside mz_grid_tensor.
            self.register_buffer(
                "_rev_bin_arange",
                torch.arange(self.n_bins, dtype=torch.long),
                persistent=False,
            )

        # ===== Intensity-space compression for the shape terms =====
        # Applies I -> I**intensity_loss_power to both prediction and target
        # inside the loss only, which reweights the shape gradient toward the
        # non-base peaks. Because the model's output space stays raw, the
        # existence threshold, count calibration and every evaluation path are
        # unaffected and no inverse transform is needed at inference. A value of
        # 1.0 is exactly the uncompressed behaviour. The clamp before the power
        # is required: d/dx x**p is unbounded at x = 0 for p < 1.
        self.intensity_loss_power = cfg.intensity_loss_power

        # ===== Pairwise ranking over the dominant peaks =====
        # Cosine-family objectives are largely insensitive to the ORDER of the
        # strongest peaks: swapping the intensities of the first and second peak
        # barely moves them, while it is exactly what a library search is most
        # sensitive to. This adds a margin ranking loss over every ordered pair
        # among the reference top-K peaks, so the model is penalised directly
        # whenever it ranks a weaker reference peak above a stronger one.
        self.use_pairwise_rank_loss = cfg.use_pairwise_rank_loss
        self.w_pairwise_rank = cfg.w_pairwise_rank
        self.pairwise_rank_k = cfg.pairwise_rank_k
        self.pairwise_rank_margin = cfg.pairwise_rank_margin





        # ===== Conditioning dropout =====
        # With probability cond_dropout_p a training step replaces the molecule
        # summary with a null (zero) condition, so the model also learns the
        # unconditional distribution. At inference the two predictions can be
        # extrapolated apart by guidance_scale; a scale of 1.0 is the plain
        # conditional prediction.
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
        # Was: self.reverse_diffusion(input_tensor, t) where input_tensor =
        # cat([x_t, dependency]) - a positional-argument bug. reverse_diffusion's
        # signature is forward(x, dependency, t=None), so that call silently
        # passed the *timestep* into the dependency slot and left t=None,
        # meaning the denoiser's time-embedding path (`if t is not None`)
        # never ran for the entire training/inference run - the transformer
        # had no way to tell which point in the reverse process it was at.
        # The pre-concatenation of dependency into x was itself a workaround
        # for dependency never reaching the network correctly; it happened
        # to keep tensor shapes consistent only because the time embedding
        # was simultaneously (silently) skipped. Passing x_t and dependency
        # separately, with t passed through properly, matches how
        # reverse_diffusion.encoder was actually sized (latent_dim +
        # time_embed_dim) and lets both the time conditioning and the
        # dependency_proj/FiLM branch receive the tensors they expect.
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
        with. Replaces the old atom-count-scaled _expand_slots entirely. """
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
            # Keep a consistent 3D (1, n_bins, D) shape through the whole
            # diffusion process even for a single unbatched molecule -
            # q_sample's alpha_cumprod[t].view(-1,1,1) otherwise implicitly
            # broadcast-promotes a 2D z to 3D partway through, which still
            # computes the right values but does it via the same silent
            # broadcasting this whole codebase has repeatedly gotten bitten
            # by (see the batch_size fix above); doing it explicitly here
            # keeps every downstream tensor's shape self-consistent.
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
            # Condition every refinement step on mol_summary, not the raw
            # `dependency` tensor (real at train time, always zero at test -
            # see molecule_film above). Without this, molecule identity only
            # ever enters once, in z before noise is added, and gets diluted
            # by the noise/denoise cycle with no reinforcement, which
            # collapses the dominant peak onto one structure-independent
            # bin.
            x_t_minus_1, predicted_noise = self.p_sample(x_t, current_t, mol_summary)

            x_dep = self.molecule_film(x_t_minus_1, mol_summary)  # (..., n_bins, C)

            # ===== dense per-bin intensity decode =====
            # Independent regression per bin (non-negative, unbounded) - no
            # cross-bin competition/normalization, so no entmax/softmax
            # collapse dynamics are possible here. bin_baseline (see
            # __init__) carries the corpus-wide "how common is this bin"
            # prior explicitly, so decoder_I_dense's output only has to
            # represent this molecule's deviation from it.
            I_deviation = self.decoder_I_dense(x_dep).squeeze(-1)  # (..., n_bins)
            I_logit = self.bin_baseline + I_deviation

            # ----- blend in the neutral-loss-indexed head -----
            # Bin k of the reverse head means "neutral loss of k Da", so absolute
            # output bin j is served by the reverse head's entry at (molwt_bin - j).
            if self.use_reverse_mz_head:
                I_rev_nl = self.decoder_I_reverse(x_dep).squeeze(-1)   # (..., n_bins), neutral-loss coords
                rev_gate = torch.sigmoid(self.decoder_reverse_gate(x_dep).squeeze(-1))
                mol_weight_rev = feature_tensor[..., 2]                 # raw Daltons
                molwt_bin = torch.round(
                    (mol_weight_rev - MZ_MIN) / BIN_WIDTH
                ).long().clamp(0, self.n_bins - 1).reshape(-1)          # (1,) or (B,)
                # Work on a guaranteed-2D view so the gather is correct for
                # both the batched and the single-molecule call shapes, then
                # restore the caller's rank (same unsqueeze(0)/squeeze(0)
                # discipline loss_fn uses on these same tensors).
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

            # ===== real-valued m/z: parabolic peak interpolation =====
            # At each bin that's a local intensity maximum, fit a parabola
            # through it and its two neighbors' predicted intensities and
            # take the vertex offset (see __init__). Bounded to +/-0.5 Da
            # so a refined position can never cross into the adjacent
            # nominal-mass bin, leaving the evaluation binning unaffected.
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
        computed directly, bin-for-bin, replacing the old OT/nearest-mz-
        matching machinery entirely.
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
                # A zero target bin must stay exactly zero, otherwise every
                # empty bin acquires a constant (1e-8)^p floor and the
                # sparsity target is no longer sparse.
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

            # ----- top-1 peak identity (see w_top1_ce in __init__) -----
            # Sharp categorical signal on "which single bin is the true
            # dominant peak," complementing the smooth per-bin regression/
            # distributional losses above, which average out disagreement
            # over all N_BINS bins rather than concentrating pressure on the
            # one decision (top-1 identity) that was observed to collapse.
            top1_true_idx = tgt_I.argmax(dim=-1)
            top1_ce_loss = F.cross_entropy(pred_I_logit, top1_true_idx)
            total_top1_ce_loss += top1_ce_loss

            # ----- sparsity (see w_sparsity in __init__) -----
            # A blanket L1 over every bin shrinks the whole spectrum
            # roughly proportionally, without separating target-positive
            # from target-empty bins. The target is available during
            # training, so the penalty is applied only at bins the target
            # says are empty, leaving the magnitude and KL terms to supply
            # the gradient at the bins that carry a peak.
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
                    # Ratio < 1 for simple molecules tightens the limit,
                    # > 1 for complex ones loosens it; clamped both ways so
                    # it can only rescale the base slack, never invert it.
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


            # (pred_mz's real-valued residual is now a deterministic
            # function of pred_I - see forward() - so it needs no
            # regularizing loss term of its own; pred_I is already fully
            # supervised above.)

            # ----- distributions on the shared, ordered m/z axis -----
            eps = 1e-8
            p = tgt_I / (tgt_I.sum(dim=-1, keepdim=True) + eps)
            q = pred_I / (pred_I.sum(dim=-1, keepdim=True) + eps)

            kl_loss = torch.sum(p * torch.log((p + eps) / (q + eps)), dim=-1).mean()
            total_kl_loss += kl_loss

            # Exact closed-form 1D Wasserstein-1 (earth mover's distance):
            # valid because p and q share the same fixed, ordered support,
            # so W1 = integral of |CDF_p - CDF_q}| over the axis - no
            # entropic-regularized Sinkhorn approximation needed (replaces
            # the old ot_pair_loss/sinkhorn_transport entirely).
            cdf_p = torch.cumsum(p, dim=-1)
            cdf_q = torch.cumsum(q, dim=-1)
            wass_comp = ((cdf_p - cdf_q).abs().sum(dim=-1) * BIN_WIDTH).mean()

            ub_penalty = self.intensity_upper_bound_penalty(pred_I, max_val=1.2, weight=1.0)

            # noise / recon / L2 (generic diffusion terms, unrelated to the
            # spectrum representation - unchanged from the slot-based design)
            # Both noise_pred_loss and recon_loss are only meaningful when a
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
            # Dynamic Wasserstein <-> KL schedule: the annealing weight is
            # applied to an exact pairing on the shared m/z axis. loss_mode
            # selects which of the weighting variants is used.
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
            # ===== Multi-sample inference averaging =====
            # Reverse diffusion draws fresh noise at every t > 0, so a single sample
            # carries sampling variance on top of what the model has learned.
            # Averaging the per-bin intensity curve over n_samples independent draws
            # of the same molecule averages that variance out. m/z is re-derived from
            # the AVERAGED curve rather than averaged across each draw's own refined
            # positions, since local-max positions can shift between draws.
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

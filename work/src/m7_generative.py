import numpy as np


def kl_divergence_standard_normal(mu, logvar):
    mu = np.asarray(mu, dtype=np.float64)
    logvar = np.asarray(logvar, dtype=np.float64)
    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - 1.0 - logvar)


def vae_loss(x, x_hat, mu, logvar, beta=1.0):
    x = np.asarray(x, dtype=np.float64)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    recon = 0.5 * np.sum((x - x_hat) ** 2)
    kl = kl_divergence_standard_normal(mu, logvar)
    return (recon + beta * kl) / len(x)


def reparameterize(mu, logvar, rng):
    eps = rng.normal(size=np.shape(mu))
    return np.asarray(mu) + np.exp(0.5 * np.asarray(logvar)) * eps


def pca_reconstruct(train_thumbnails, eval_thumbnails, n_components=8):
    from sklearn.decomposition import PCA
    x_train = np.asarray(train_thumbnails, dtype=np.float64).reshape(len(train_thumbnails), -1)
    x_eval = np.asarray(eval_thumbnails, dtype=np.float64).reshape(len(eval_thumbnails), -1)
    pca = PCA(n_components=n_components, random_state=17)
    pca.fit(x_train)
    recon = pca.inverse_transform(pca.transform(x_eval))
    norm_mse = float(0.5 * ((recon - x_eval) ** 2).sum(axis=1).mean())
    return recon, norm_mse


def build_vae(input_dim=256, hidden=64, latent=8):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU())
            self.mu = nn.Linear(hidden, latent)
            self.logvar = nn.Linear(hidden, latent)
            self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                     nn.Linear(hidden, input_dim), nn.Sigmoid())

        def forward(self, x):
            h = self.enc(x)
            mu, logvar = self.mu(h), self.logvar(h)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            return self.dec(z), mu, logvar

        def decode(self, z):
            return self.dec(z)

    return VAE()


def vae_torch_loss(x, x_hat, mu, logvar, beta=1.0):
    import torch
    recon = 0.5 * ((x - x_hat) ** 2).sum()
    kl = 0.5 * (mu ** 2 + torch.exp(logvar) - 1.0 - logvar).sum()
    return (recon + beta * kl) / x.shape[0]


def build_gan(z_dim=2, hidden=64):
    import torch.nn as nn
    act = lambda: nn.LeakyReLU(0.2)
    G = nn.Sequential(nn.Linear(z_dim, hidden), act(), nn.Linear(hidden, hidden), act(),
                      nn.Linear(hidden, 2))
    D = nn.Sequential(nn.Linear(2, hidden), act(), nn.Linear(hidden, hidden), act(),
                      nn.Linear(hidden, 1))
    return G, D


def gan_step(D, G, real, z, opt_d, opt_g):
    import torch
    import torch.nn.functional as F

    real_logits = D(real)
    fake = G(z).detach()
    fake_logits = D(fake)
    loss_d = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits)) \
        + F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()

    out = D(G(z))
    loss_g = F.binary_cross_entropy_with_logits(out, torch.ones_like(out))
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
    return float(loss_d.item()), float(loss_g.item())


def modes_covered(samples, centers, radius=0.3, min_points=10):
    samples = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    dists = np.sqrt(((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    nearest = dists.argmin(axis=1)
    min_d = dists.min(axis=1)
    covered = []
    for c in range(len(centers)):
        covered.append(int((nearest == c).sum()) >= min_points)
    outside = float((min_d > radius).mean())
    return {"modes_covered": int(sum(covered)), "n_modes": len(centers),
            "outside_fraction": outside}

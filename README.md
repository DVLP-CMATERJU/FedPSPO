# FedPSPO: Reinforcement-Driven Hyperparameter Adaptation for Federated Medical Image Classification under Non-IID Data

> Reinforcement learning-based adaptive federated learning for privacy-preserving medical image classification

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![CUDA](https://img.shields.io/badge/CUDA-GPU-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Overview

FedPSPO (**Federated Proximal Smoothing Policy Optimization**) is a federated learning framework that adapts its own hyperparameters during training.

When client data are non-IID, fixed hyperparameters such as those in FedAvg often cause client drift and unstable convergence. FedPSPO treats each communication round as a step of a **Markov decision process (MDP)**. An RL agent trained with **proximal policy optimization (PPO)**, with **temporal action smoothing**, reads server-side validation feedback and sets, in every round $t$:

- the client learning rate $\eta_t$
- the number of local epochs $E_t$
- the server aggregation weight $\lambda_t$
- the number of selected features $N_t$
- the number of client clusters $K_t$

Every action lies in a bounded feasible set $\mathcal{A}$, so FedPSPO keeps the non-convex convergence guarantee of FedAvg with two-sided learning rates, whatever the policy learns.

FedPSPO is evaluated on three **MedMNIST v2** datasets (**BloodMNIST**, **DermaMNIST**, **PneumoniaMNIST**) against **FedAvg**, **FedProx** and **SCAFFOLD** under an identical protocol.

---

## Highlights

- Federated optimization cast as an MDP, solved with PPO (clipped objective, actor-critic, GAE)
- Temporal policy smoothing, so hyperparameters change gradually between rounds
- Multi-objective reward: accuracy, loss and global-model stability
- Feature-based client clustering for aggregation (top-$N_t$ features, $K_t$ clusters)
- Bounded actions that preserve the FedAvg convergence guarantee
- ResNet-18 backbone at 224 × 224
- Non-IID clients (Dirichlet label skew)
- Three datasets, three seeds, three FL baselines
- Ablation study (7 variants) and non-IID sweep (Dirichlet $\alpha$ = 0.1, 0.5, 1.0)
- About 30% lower wall-clock time per round than the baselines, with less than 0.15 s of server-side overhead per round

---

## Method

```
                 +------------------------------------------+
                 |          PPO agent (server)              |
                 |  state s_t -> action a_t -> smooth ã_t   |
                 +--------------------+---------------------+
                                      |
                 smoothed ã_t = (η_t, E_t, λ_t, N_t, K_t)
                                      |
      -----------------------------------------------------------
      |                |                 |                     |
  Client 1         Client 2          Client 3              Client 4
  local SGD        local SGD         local SGD             local SGD
  (η_t, E_t)       (η_t, E_t)        (η_t, E_t)            (η_t, E_t)
      |                |                 |                     |
      ------ model updates ΔW_t^k + feature embeddings ----------
                                      |
        Feature selection (top-N_t) + k-means clustering into K_t groups
                                      |
          Cluster-balanced aggregation with server weight λ_t
                                      |
          Updated global model W_{t+1}, validated on the server
                                      |
                  Reward r_t  ->  PPO policy update (every 4 rounds)
```

### 1. State

At the start of round $t$ the agent observes

$$
s_t=\big[L_t^{val},\ A_t^{val},\ \Delta L_t,\ \Delta A_t,\ \cos(W_t,W_{t-1})\big]
$$

where $L_t^{val}$ and $A_t^{val}$ are the validation loss and accuracy of the global model $W_t$, $\Delta L_t$ and $\Delta A_t$ are their changes since the previous round, and $\cos(W_t,W_{t-1})$ is the cosine similarity between successive global models.

### 2. Action and feasible set

The policy $\pi_\theta$ outputs

$$
a_t=[\eta_t,\ E_t,\ \lambda_t,\ N_t,\ K_t]\sim\pi_\theta(\cdot\mid s_t)
$$

A scaled sigmoid maps each output into its interval of the feasible set

$$
\mathcal{A}=[\eta_{\min},\eta_{\max}]\times[E_{\min},E_{\max}]\times[\lambda_{\min},\lambda_{\max}]\times[N_{\min},N_{\max}]\times[K_{\min},K_{\max}]
$$

and $E_t$, $N_t$, $K_t$ are rounded to integers.

| Action | Meaning | Range in $\mathcal{A}$ | Initial |
|---|---|---|---|
| $\eta_t$ | client learning rate (log scale) | $10^{-4}$ to $10^{-1}$ | 0.01 |
| $E_t$ | local epochs | 1 to 5 | 5 |
| $\lambda_t$ | server aggregation weight | 0.05 to 1.5 | 0.1 |
| $N_t$ | selected embedding features | 32 to 512 | 256 |
| $K_t$ | client clusters | 1 to number of clients (4) | 2 |

### 3. Temporal action smoothing

$$
\tilde a_t=\rho\,\tilde a_{t-1}+(1-\rho)\,a_t,\qquad \rho=0.25
$$

$\tilde a_{t-1}$ is the action deployed in the previous round. Because $\mathcal{A}$ is convex, $\tilde a_t$ is always feasible.

### 4. Local training

Each client $k$ trains on its private data $D_k$ and sends back only the weight difference:

$$
W_{t+1}^{k}=\operatorname{LocalTrain}(W_t,D_k,\eta_t,E_t),\qquad \Delta W_t^k=W_{t+1}^k-W_t
$$

Each client also sends the average penultimate-layer feature vector of its updated model, computed over 256 of its local images.

### 5. Cluster-balanced aggregation

The server keeps the $N_t$ embedding features that vary most across clients, groups the clients into clusters $\mathcal{C}_1,\dots,\mathcal{C}_{K_t}$ with $k$-means, and aggregates:

$$
W_{t+1}=W_t+\lambda_t\,\frac{1}{K_t}\sum_{j=1}^{K_t}\sum_{k\in\mathcal{C}_j}\frac{n_k}{n_{\mathcal{C}_j}}\,\Delta W_t^k,\qquad n_{\mathcal{C}_j}=\sum_{k\in\mathcal{C}_j}n_k
$$

Each cluster gets the same weight. With $K_t=1$ this reduces to FedAvg weighting.

### 6. Stability and reward

$$
C_{t+1}=\frac{W_{t+1}\cdot W_t}{\lVert W_{t+1}\rVert\,\lVert W_t\rVert}
$$

$$
r_t=\beta_1A_{t+1}^{val}-\beta_2L_{t+1}^{val}+\beta_3C_{t+1},\qquad(\beta_1,\beta_2,\beta_3)=(1.0,\ 1.0,\ 0.5)
$$

The transition $(s_t,a_t,r_t,s_{t+1})$ is stored in the rollout buffer.

### 7. PPO policy update (every 4 rounds)

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}
$$

```math
L^{CLIP}(\theta)=\mathbb{E}_t\Big[\min\big(r_t(\theta)\hat{A}_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\big)\Big],\qquad \epsilon=0.2
```

$\hat A_t$ is estimated with GAE ($\gamma=0.99$, $\lambda_{GAE}=0.95$).

### 8. Agent objective

$$
\max_{\theta}\ J(\theta)=\mathbb{E}_{\pi_\theta}\Big[\sum_{t=0}^{T-1}\gamma^{t}r_t\Big]\quad \text{s.t.}\quad \tilde a_t\in\mathcal{A},\ \ 0\le\rho\le1,\ \ \beta_1,\beta_2,\beta_3\ge0
$$

### 9. Convergence (Theorem 1)

Under $L$-smoothness, bounded gradient variance $\sigma^2$, bounded heterogeneity $\zeta^2$ and bounded actions, with $\eta_{\max}\le 1/(8L\tau_{\max})$ and $\lambda_{\max}\eta_{\max}\le 1/(\tau_{\max}L)$:

```math
\min_{0\le t\lt T}\mathbb{E}\lVert\nabla f(W_t)\rVert^2\le\frac{f(W_0)-f^*}{c\,\Delta_{\min}T}+\frac{\Delta_{\max}}{\Delta_{\min}}\,\Phi_{\max}
```

where $\Delta_{\min}=\lambda_{\min}\eta_{\min}\tau_{\min}$, $\Delta_{\max}=\lambda_{\max}\eta_{\max}\tau_{\max}$, and $\tau_t$ is the number of local SGD steps set by $E_t$. The bound holds for any learned policy.

---

## Datasets

All three come from **MedMNIST v2**. The 224 × 224 versions are used.

| Dataset | Task | Classes | Images |
|---|---|---|---|
| BloodMNIST | blood cell microscopy | 8 | 17,092 |
| DermaMNIST | dermatoscopy | 7 | 10,015 |
| PneumoniaMNIST | chest X-ray, pneumonia vs normal | 2 | 5,856 |

The training set is split across **$m=4$ clients** with a Dirichlet label-skew partition, $\mathbf{q}_c\sim\mathrm{Dir}(\alpha\mathbf{1}_m)$ for each class $c$, with **$\alpha=0.5$**. The official validation split is used on the server for the reward, and the official test split is used for evaluation only.

---

## Repository structure

```
FedPSPO/
├── FedPSPO.ipynb      # all experiments (3 cells, see below)
├── README.md
├── requirements.txt
└── images/            # figures from the paper (optional)
```

`FedPSPO.ipynb` has three code cells:

| Cell | What it does | Output |
|---|---|---|
| 1. Main experiments | Seed 42: 4 methods × 3 datasets, 7 ablations, Dirichlet 0.1 / 1.0 sweep, tables and figures | one JSON per run, `SUMMARY.txt`, figures |
| 2. Extra seeds | Seeds 7 and 123 for the 12 main runs; mean ± std over the three seeds and win counts | `*_s7.json`, `*_s123.json`, `SUMMARY_SEEDS.txt` |
| 3. Curves figure | Test accuracy per round, mean over seeds, all methods and datasets | `curves_all.pdf`, `curves_all.png` |

All outputs are written to `/kaggle/working/fedpspo_outputs/`.

---

## How to run

The notebook was developed and run on **Kaggle with a GPU**.

1. Download the MedMNIST v2 files `bloodmnist_224.npz`, `dermamnist_224.npz` and `pneumoniamnist_224.npz` from [medmnist.com](https://medmnist.com/) (Zenodo), and attach them to the notebook as a Kaggle dataset.
2. Run the cells in order.
3. Finished runs are skipped automatically. If the session time limit is reached (`TIME_BUDGET_H`), save the version, attach its output as an input, and run again. The notebook continues where it stopped.

To run outside Kaggle, change `OUT` and the `/kaggle/input/` search path in `find_npz` to local folders.

### Requirements

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
torch>=2.0
torchvision
numpy
scikit-learn
statsmodels
matplotlib
```

---

## Configuration

The main settings are at the top of cell 1. The code names map to the paper's notation as shown in the comments.

```python
SEED = 42; NUM_CLIENTS = 4; ROUNDS = 40; BATCH = 64; IMG = 224   # m = 4, T = 40
INIT   = dict(lr=0.01, E=5, lam=0.1, N=256, K=2)                  # η_0, E_0, λ_0, N_0, K_0
BOUNDS = dict(lr=(1e-4, 1e-1), E=(1, 5), lam=(0.05, 1.5), N=(32, 512))   # feasible set A
PPO    = dict(clip=0.2, epochs=4, buf=4, gamma=0.99, gae=0.95, lr=3e-4)  # ε, update every 4 rounds, γ, λ_GAE
SMOOTH = 0.25; BETA = (1.0, 1.0, 0.5); PROX_MU = 0.01             # ρ, (β1, β2, β3), FedProx μ
```

---

## Model components

**Global model:** ResNet-18 trained from scratch, with a linear classification head.

**PPO agent:** actor-critic MLPs (2 × 64, tanh), Gaussian policy over 5 continuous actions, clipped PPO objective with GAE, temporal action smoothing with $\rho=0.25$.

**Server:** feature-based client clustering (top-$N_t$ embedding features by variance across clients, $k$-means with $K_t$ clusters), cluster-balanced aggregation, adaptive server weight $\lambda_t$.

**Baselines:** FedAvg, FedProx ($\mu=0.01$) and SCAFFOLD, all using the same backbone, clients, rounds and data split ($\eta=0.01$, $E=5$, $\lambda=1$).

---

## Results

Test results, mean ± std over seeds 42, 7 and 123. ResNet-18, 4 clients, Dirichlet $\alpha=0.5$, 40 rounds, final-round model (no checkpoint selection).

| Dataset | Method | Accuracy (%) | AUC (%) | s / round |
|---|---|---|---|---|
| BloodMNIST | FedAvg | 96.03 ± 2.96 | 99.83 ± 0.14 | 98.0 |
| | FedProx | 97.38 ± 1.54 | 99.90 ± 0.03 | 99.0 |
| | SCAFFOLD | 96.14 ± 1.90 | 99.81 ± 0.13 | 97.9 |
| | **FedPSPO** | **97.74 ± 1.42** | **99.90 ± 0.04** | **65.5** |
| DermaMNIST | FedAvg | 73.23 ± 3.33 | 89.64 ± 2.30 | 60.9 |
| | FedProx | 74.16 ± 2.12 | 89.58 ± 1.88 | 61.4 |
| | SCAFFOLD | 72.17 ± 2.28 | 90.40 ± 1.94 | 59.0 |
| | **FedPSPO** | **75.48 ± 1.20** | **92.07 ± 0.47** | **41.0** |
| PneumoniaMNIST | FedAvg | 78.74 ± 11.01 | 94.27 ± 0.65 | 36.3 |
| | FedProx | 79.65 ± 12.13 | 93.44 ± 3.00 | 37.1 |
| | SCAFFOLD | 82.59 ± 8.21 | **95.71 ± 0.99** | 35.8 |
| | **FedPSPO** | **83.60 ± 7.75** | 93.12 ± 3.02 | **25.3** |

- FedPSPO has the highest mean accuracy on all three datasets and beats FedAvg on every seed on BloodMNIST and PneumoniaMNIST.
- Its margin over FedProx on BloodMNIST is small (+0.36 points).
- All methods are unstable on PneumoniaMNIST. Accuracy varies a lot across seeds while AUC stays high, because the decision threshold shifts under extreme binary label skew. SCAFFOLD has the best AUC there.
- On DermaMNIST, FedPSPO matches the centralized ResNet-18 at the same input size (75.48% vs 75.4%) without sharing images.

---

## Visualizations

The notebook produces:

- test-accuracy curves per round for all methods (`curves_all.pdf`)
- per-dataset training curves (`<dataset>_curves.pdf`)
- the ablation bar chart (`bloodmnist_ablation.pdf`)
- confusion matrices (`<dataset>_confusion.pdf`)
- per-client class distributions (`<dataset>_client_split.pdf`)
- latent feature maps at the first and last round (`bloodmnist_latent.pdf`)
- McNemar test results against each baseline, $\chi^2=\frac{(|b-c|-1)^2}{b+c}$, and the ranges of hyperparameters the agent actually used (in `SUMMARY.txt`)

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{FedPSPO2026,
  title     = {FedPSPO: Reinforcement-Driven Hyperparameter Adaptation for Federated Medical Image Classification under Non-IID Data},
  author    = {Hazra, Animesh and Majumdar, Shreyan and Mahmud, Zaid and Das, Nibaran},
  booktitle = {Proceedings of the IEEE International Conference on Research in Computational Intelligence and Communication Networks (ICRCICN)},
  publisher = {IEEE},
  year      = {2026}
}
```

---

## Future work

- Combining FedPSPO with drift correction such as SCAFFOLD control variates, and a tighter $\lambda_{\max}$
- Class-balanced losses or rewards for the low macro F1 on DermaMNIST
- Larger numbers of clients and partial participation
- Real multi-institutional data instead of simulated splits
- Differential privacy and secure aggregation
- Personalized and asynchronous federated learning

---

## License

This repository is released under the MIT License.

---

## Acknowledgements

- [MedMNIST v2](https://medmnist.com/) (Yang et al., 2023)
- [PyTorch](https://pytorch.org/)
- PPO (Schulman et al., 2017)
- FedAvg (McMahan et al., 2017), FedProx (Li et al., 2020), SCAFFOLD (Karimireddy et al., 2020)

---

## Contact

For questions or collaboration, please open an issue in this repository.

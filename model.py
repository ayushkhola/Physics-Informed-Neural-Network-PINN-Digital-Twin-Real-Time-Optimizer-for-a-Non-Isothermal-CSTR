import time
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

ckpt = torch.load('models/pinn_cstr.pt', map_location='cpu', weights_only=False)
sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else (ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else (ckpt.state_dict() if hasattr(ckpt, 'state_dict') else ckpt))

class CSTR_PINN(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x):
        return self.net(x)

pinn_model = CSTR_PINN(hidden_dim=64)
pinn_model.load_state_dict(sd)
pinn_model.eval()

V, CA0 = 100.0, 1.0
k0, E_R, dH, rho, Cp, UA = 7.2e10, 8750.0, -50000.0, 1000.0, 0.239, 50000.0

def cstr_odes(t, y, T0, q, Tc):
    CA, T = y
    k = k0 * np.exp(-E_R / T)
    r = k * CA
    dCA_dt = (q / V) * (CA0 - CA) - r
    dT_dt = (q / V) * (T0 - T) + (-dH / (rho * Cp)) * r + (UA / (V * rho * Cp)) * (Tc - T)
    return [dCA_dt, dT_dt]

def step_true_plant(CA, T, T0=350.0, q=100.0, Tc=300.0, dt=0.25):
    sol = solve_ivp(cstr_odes, [0, dt], [CA, T], args=(T0, q, Tc), method='RK45')
    return float(sol.y[0, -1]), float(sol.y[1, -1])

def pinn_predict_horizon(ca_init, T_init, T0, q, Tc, horizon=5.0, steps=50):
    t_grid = np.linspace(0.0, horizon, steps)
    inp = np.column_stack([
        t_grid / 10.0,
        np.full_like(t_grid, ca_init),
        np.full_like(t_grid, (T_init - 350.0) / 50.0),
        np.full_like(t_grid, (T0 - 350.0) / 50.0),
        np.full_like(t_grid, (q - 100.0) / 50.0),
        np.full_like(t_grid, (Tc - 300.0) / 30.0),
    ])
    with torch.no_grad():
        preds = pinn_model(torch.tensor(inp, dtype=torch.float32)).numpy()
    ca_pred = np.clip(preds[:, 0], 0.0, 1.0)
    T_pred = preds[:, 1] * 50.0 + 350.0
    return t_grid.tolist(), ca_pred.tolist(), T_pred.tolist()

def optimize_controls(ca_init, T_init, T0, T_max=395.0, ca_target=0.15):
    t0 = time.perf_counter()
    def objective(u):
        q_val, Tc_val = u[0], u[1]
        _, ca_p, T_p = pinn_predict_horizon(ca_init, T_init, T0, q_val, Tc_val, horizon=5.0, steps=25)
        ca_p = np.array(ca_p)
        T_p = np.array(T_p)
        penalty = np.sum(np.maximum(0.0, T_p - T_max) ** 2) * 100.0
        cost = np.mean((ca_p - ca_target) ** 2) + 1e-4 * ((Tc_val - 300.0) ** 2 + (q_val - 100.0) ** 2)
        return float(cost + penalty)
    res = minimize(objective, x0=[100.0, 300.0], bounds=[(80.0, 120.0), (290.0, 315.0)], method='L-BFGS-B')
    q_opt, Tc_opt = float(res.x[0]), float(res.x[1])
    t_g, ca_g, T_g = pinn_predict_horizon(ca_init, T_init, T0, q_opt, Tc_opt, horizon=5.0, steps=50)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        'q_opt': round(q_opt, 2),
        'Tc_opt': round(Tc_opt, 2),
        'predicted_final_CA': round(ca_g[-1], 4),
        'predicted_peak_T': round(max(T_g), 2),
        'safe': bool(max(T_g) <= T_max),
        'solve_time_ms': elapsed_ms
    }

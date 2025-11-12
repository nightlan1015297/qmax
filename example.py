import jax
import jax.numpy as jnp
import optax
import qmax.hilbert as hilbert
import qmax.ansatz as ansatz
from qmax.ansatz import flax as qmax_models # Avoid namespace collision
import qmax.sampler as sampler
import qmax.operator as operator
import qmax.driver.vmc as vmc

# 1. Define System
hi = hilbert.Particle(N=1, dim=1)
model = qmax_models.Gaussian(hilbert=hi)
key = jax.random.PRNGKey(0)

# 2. Define FULL parameter PyTree
key_wfn, key_sys = jax.random.split(key, 2)
wfn_params, wfn_apply = ansatz.create_flax_ansatz(model, hi, key_wfn)

params = {
    'wavefunction': wfn_params['wavefunction'],
    'system': {'omega': jnp.array(1.0)}
}

# 3. Define User-Specific Functions
def my_log_psi_apply(p, samples):
    return model.apply({'params': p['wavefunction']}, samples)

def my_local_energy_fn(p, samples):
    log_psi_fn = lambda p_inner, s: my_log_psi_apply(p_inner, s)
    E_kin = operator.continuous.kinetic_laplacian(log_psi_fn, p, samples)
    omega = p['system']['omega']
    x = samples[:, 0, 0]
    E_pot = 0.5 * (omega**2) * (x**2)
    return E_kin + E_pot

# 4. Initialize VMC
n_chains = 1000
opt = optax.adam(1e-3)
vmc_loss_grad_fn = vmc.create_loss_and_grad(my_log_psi_apply, my_local_energy_fn)

key_init, key = jax.random.split(key)
sampler_rule = sampler.rules.ContinuousGaussian(hilbert=hi, sigma=1.0)
sampler_state = sampler.metropolis.init(key_init, hi, sampler_rule, my_log_psi_apply, params, n_chains)

vmc_state = vmc.VMCState(
    params=params,
    sampler_state=sampler_state,
    optimizer_state=opt.init(params),
    step=0,
    rng_key=key
)

print("Initialization complete. Running one VMC step...")

# 5. Run VMC Step
vmc_state, metrics = vmc.step(
    state=vmc_state,
    sampler_rule=sampler_rule,
    log_psi_apply=my_log_psi_apply,
    local_energy_fn=my_local_energy_fn,
    vmc_loss_grad_fn=vmc_loss_grad_fn,
    optimizer=opt,
    sampler_steps=10
)

print(f"Step: {vmc_state.step}, Energy: {metrics['energy']:.6f}")
print(f"Trained Omega: {vmc_state.params['system']['omega']:.6f}")
print(f"Acceptance Rate: {metrics['acceptance']:.4f}")

# Correctly access the 'alpha' parameter from the Gaussian model
print(f"Trained Alpha: {vmc_state.params['wavefunction']['alpha'][0]:.6f}")

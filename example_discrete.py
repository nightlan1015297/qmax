import jax
import jax.numpy as jnp
import optax
import qmax.hilbert as hilbert
import qmax.ansatz as ansatz
from qmax.ansatz import flax as qmax_models
from qmax.operator import discrete as discrete_op
import qmax.driver.vmc as vmc
import qmax.sampler as sampler

def run_discrete_vmc():
    """
    An example workflow for a discrete system (1D Heisenberg model).
    """
    key = jax.random.PRNGKey(42)

    # 1. Define the Hilbert space (a small spin chain)
    n_spins = 6
    hi = hilbert.Spin(N=n_spins, S=0.5)

    # 2. Define the Hamiltonian (1D Heisenberg model)
    hamiltonian = discrete_op.Heisenberg1D(hilbert=hi, J=1.0)

    # 3. Define the Ansatz (RBM)
    model = qmax_models.RBM(hilbert=hi, alpha=1)
    params, log_psi_apply = ansatz.create_flax_ansatz(model, hi, key)

    # 4. Define the local energy function
    local_energy_fn = discrete_op.create_local_energy_fn(hamiltonian, log_psi_apply)

    # 5. Initialize the VMC driver
    n_chains = 2000
    opt = optax.adam(learning_rate=1e-2)

    vmc_loss_grad_fn = vmc.create_loss_and_grad(log_psi_apply, local_energy_fn)

    key, subkey = jax.random.split(key)
    sampler_rule = sampler.rules.LocalSpinFlip(hilbert=hi)
    sampler_state = sampler.metropolis.init(subkey, hi, sampler_rule, log_psi_apply, params, n_chains)

    vmc_state = vmc.VMCState(
        params=params,
        sampler_state=sampler_state,
        optimizer_state=opt.init(params),
        step=0,
        rng_key=key
    )

    print("Starting VMC optimization for the 1D Heisenberg model...")
    print(f"System size: {n_spins} spins")

    # 6. Run the VMC loop
    n_steps = 100
    for i in range(n_steps):
        vmc_state, metrics = vmc.step(
            state=vmc_state,
            sampler_rule=sampler_rule,
            log_psi_apply=log_psi_apply,
            local_energy_fn=local_energy_fn,
            vmc_loss_grad_fn=vmc_loss_grad_fn,
            optimizer=opt,
            sampler_steps=10
        )
        if i % 10 == 0 or i == n_steps - 1:
            print(f"Step: {i:3d}, Energy: {metrics['energy']:.6f}, "
                  f"Variance: {metrics['energy_var']:.6f}, "
                  f"Acceptance: {metrics['acceptance']:.4f}")

    print("\nOptimization finished.")
    # For N=6, the exact ground state energy is approx -2.716 J
    # This VMC run should get reasonably close.

if __name__ == "__main__":
    run_discrete_vmc()

import numpy as np
import matplotlib.pyplot as plt

S0 = 100
mu = 0.08
sigma = 0.20
days = 21
paths = 10000
dt = 1/252

#Random shocks
Z = np.random.randn(paths)
drift = (mu - 0.5 * sigma**2) * (days * dt)
diffusion = sigma * np.sqrt(days * dt) * Z

# Terminal prices
ST = S0 * np.exp(drift + diffusion)

# Returns as a percentage
returns = (ST - S0) / S0

VaR95 = -np.percentile(returns, 5)
VaR99 = -np.percentile(returns, 1)
CVaR95 = -returns[returns <= np.percentile(returns, 5)].mean()

print(f"VaR 95%: {VaR95:.2%}")
print(f"VaR 99%: {VaR99:.2%}")
print(f"CVaR 95%: {CVaR95:.2%}")

plt.hist(returns, bins=50, alpha=0.7)
plt.axvline(-VaR95, color='r', linestyle='--', label=f'VaR95 = {VaR95:.2%}')
plt.axvline(-VaR99, color='k', linestyle='--', label=f'VaR99 = {VaR99:.2%}')
plt.title("Simulated Return Distribution (1 month)")
plt.xlabel("Return")
plt.ylabel("Frequency")
plt.legend()
plt.show()
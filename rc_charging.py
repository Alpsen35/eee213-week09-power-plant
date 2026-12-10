
import numpy as np

# Circuit parameters (stated assumptions)
Vs = 10.0
R = 1000.0
C = 1000e-6

tau = R * C
Vc0 = 0.0
t_final = 5 * tau

def g(t, V):
    return (Vs - V) / (R * C)

def exact_solution(t):
    return Vs + (Vc0 - Vs) * np.exp(-t / tau)

def euler(h):
    t = 0.0
    V = Vc0

    while t < t_final - 1e-12:
        V += h * g(t, V)
        t += h

    return V

def rk4(h):
    t = 0.0
    V = Vc0

    while t < t_final - 1e-12:
        k1 = g(t, V)
        k2 = g(t + h/2, V + h*k1/2)
        k3 = g(t + h/2, V + h*k2/2)
        k4 = g(t + h, V + h*k3)

        V += h * (k1 + 2*k2 + 2*k3 + k4) / 6
        t += h

    return V

print("Exact solution:", exact_solution(t_final), "V")

print("\nMethod | Step size | Final voltage | Error")

for h in [0.1, 0.05, 0.025]:
    for name, method in [("Euler", euler), ("RK4", rk4)]:
        result = method(h)
        error = abs(result - exact_solution(t_final))
        print(name, h, result, error)

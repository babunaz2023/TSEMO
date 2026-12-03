"""Run TSEMO on the ZDT1 benchmark and plot the result.

    python examples/zdt1_example.py
"""

import numpy as np
from tsemo import TSEMO, zdt1


def main():
    d = 4
    opt = TSEMO(zdt1, lb=np.zeros(d), ub=np.ones(d), n_init=20,
                batch_size=1, seed=0)
    X_pf, Y_pf = opt.run(n_iter=40)

    print("\nFinal Pareto front (f1, f2):")
    for y in Y_pf[np.argsort(Y_pf[:, 0])]:
        print(f"  {y[0]:.4f}  {y[1]:.4f}   (true f2: {1 - np.sqrt(y[0]):.4f})")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to get the plot.")
        return
    f1 = np.linspace(0, 1, 200)
    plt.plot(f1, 1 - np.sqrt(f1), "k-", label="true Pareto front")
    plt.scatter(opt.Y[:, 0], opt.Y[:, 1], s=12, c="lightgray", label="all evaluations")
    plt.scatter(Y_pf[:, 0], Y_pf[:, 1], s=30, c="tab:red", label="TSEMO Pareto front")
    plt.xlabel("f1"); plt.ylabel("f2"); plt.legend(); plt.title("TSEMO on ZDT1")
    plt.savefig("tsemo_zdt1.png", dpi=120)
    print("\nPlot saved to tsemo_zdt1.png")


if __name__ == "__main__":
    main()

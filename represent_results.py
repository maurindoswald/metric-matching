from optimization.DiffOpt_Quadratic import DiffOpt_Quadratic
import matplotlib.pyplot as plt
import torch

def represent_results(optimizer: DiffOpt_Quadratic, appro_op, gt_op, evaluation, x_test_point):
    dev_diff = torch.minimum(torch.abs(appro_op["minimizer"]-gt_op["gt_minimizer"]), torch.abs(appro_op["minimizer"]+gt_op["gt_minimizer"]))
    dev = torch.mean(dev_diff)
    
    print(f"initial cost function value: {optimizer.loss_function_val(x_test_point)}")
    print(f"Approximate minimum: {appro_op["minimum"].item():.6f}")
    print(f"Ground truth minimum: {gt_op["gt_minimum"].item():.6f}")
    print(f"Iteration: {appro_op["iterations"]}")

    print(f"Objective error: {evaluation["objective_error"].item():.6f}")
    print(f"Minimizer error: {evaluation["minimizer_error"].item():.6f}")
    print(f"Manifold error: {evaluation["manifold_error"].item():.6f}")
    print(f"average deviation: {dev:.6f}")
    print(f"intrinsic dimension: {optimizer.d}")

    history = appro_op["history"]
    iteration = [entry["iteration"] for entry in history]
    loss = [entry["loss"] for entry in history]
    gradient_norm = [entry["gradient_norm"] for entry in history]
    step_size = [entry["step_size"] for entry in history]
    manifold_err = [entry["manifold_err"] for entry in history]

    fig, ax = plt.subplots(ncols=4, nrows=1)

    ax[0].set_title("Loss")
    ax[0].plot(iteration, loss, color="k")
    ax[0].grid()
    ax[0].axhline(y=gt_op["gt_minimum"].item(), linestyle="--", color="b")

    ax[1].set_title("Gradient norm")
    ax[1].plot(iteration, gradient_norm, color="k")
    ax[1].grid()

    ax[2].set_title("Step Size")
    ax[2].plot(iteration, step_size, color="k")
    ax[2].grid()

    ax[3].set_title(r"$x$-iterate manifold error")
    ax[3].plot(iteration, manifold_err, color="k")
    ax[3].grid(True)
    plt.show()
import torch
from optimization.DiffOpt_Quadratic import DiffOpt_Quadratic
from metric_matching.systems.mm_system import load_metric_model_from_checkpoint
from metric_matching.data.sphere.performance import (
    mean_frobenius_basis_distance,
    tangent_space_basis,
)
from represent_results import represent_results

import matplotlib.pyplot as plt



if __name__ == "__main__":
    
    D = 64
    d = 8
    B = 50
    noise_level = 0.001

    # model = load_metric_model_from_checkpoint(preferred_root="outputs/metric/sphere/2026-11-25_11-45-44/checkpoints", epoch=2899).eval()
    model = load_metric_model_from_checkpoint(preferred_root="outputs/metric/sphere/2026-12-07_12-48-18_noiselevel_01/checkpoints", epoch=2899).eval()
    torch.manual_seed(0)
    
    M = torch.randn(D, D)
    A = (M.T @ M) + 1e-2*torch.eye(D)
    
    base = torch.randn((B, d+1), dtype=torch.float32)
    base = base/torch.norm(base, dim=1, keepdim=True)
    x_test_point = torch.zeros((B, D), dtype=torch.float32) 
    if noise_level > 0:
        x_test_point += torch.randn((B, D))*noise_level

    x_test_point[:, :d+1] = base
    x_test_point.squeeze()

    x_test_point = x_test_point[4,:].unsqueeze(0)
    model.eval()


    optimizer = DiffOpt_Quadratic(model, A, x_test_point)
    
    appro_op = optimizer.optimize(h_value=0.0625)
    gt_op = optimizer.ground_truth(d)

    evaluation = optimizer.evaluate_solution(appro_op, gt_op, A, d)


    represent_results(optimizer, appro_op, gt_op, evaluation,  x_test_point)



    # print(f"initial cost function value: {optimizer.loss_function_val(x_test_point)}")
    # print(f"Approximate minimum: {appro_op["minimum"].item():.6f}")
    # print(f"Ground truth minimum: {gt_op["gt_minimum"].item():.6f}")
    # print(f"Iteration: {appro_op["iterations"]}")

    # print(f"Objective error: {evaluation["objective_error"].item():.6f}")
    # print(f"Minimizer error: {evaluation["minimizer_error"].item():.6f}")
    # print(f"Manifold error: {evaluation["manifold_error"].item():.6f}")
    # print(f"average deviation: {dev:.6f}")

    # history = appro_op["history"]
    # iteration = [entry["iteration"] for entry in history]
    # loss = [entry["loss"] for entry in history]
    # gradient_norm = [entry["gradient_norm"] for entry in history]
    # step_size = [entry["step_size"] for entry in history]
    # fig, ax = plt.subplots(ncols=3, nrows=1)
    # ax[0].plot(iteration, loss, color="k")
    # ax[0].grid()
    # ax[0].axhline(y=gt_op["gt_minimum"].item(), linestyle="--", color="b")

    # ax[1].plot(iteration, gradient_norm, color="k")
    # ax[1].grid()

    # ax[2].plot(iteration, step_size, color="k")
    # ax[2].grid()
    # plt.show()
    
    
    # gt_op = optimizer.groud_truth(d)
    # print(f"approximated minimum: {appro_op["minimum"]}")
    # print(f"gt minimum: {gt_op["gt_minimum"]}")

    # diff1 = torch.norm(appro_op["minimizer"]-gt_op["gt_minimizer"])
    # diff2 = torch.norm(appro_op["minimizer"]+gt_op["gt_minimizer"])
    # diff = min(diff1,diff2)

    # dev = torch.mean(torch.abs(appro_op["minimizer"]-gt_op["gt_minimizer"]))
    # # diff = (appro_op["minimizer"]-gt_op["gt_minimum"])
    # print(f"difference of minimizer: {diff}")
    # print(f"average deviation: {dev}")
